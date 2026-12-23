#!/usr/bin/env bash
# v2 plan, row 6 reduced: decoding next to the pipeline, then series at N = 5 for 10 minutes. Last session before the note.
# Program and rules: docs/v2_protocol.md, A24 to A26. Same structure and safety stops as scripts/v2_configs.sh.
#   scripts/v2_decode.sh --plan                        list the steps and the expected duration
#   tmux -L jmc new -s v2decode                        then, inside: scripts/v2_decode.sh  (it waits for sudo jetson_clocks)
#   tail -f results/v2/decode/2*/run.log
# 1. the decoder alone, full speed                     2. base, N = 1 in closed loop: must reproduce v1, else stop
# 3. best configuration, N = 8, 60 s: without and with decoding, alternated, 3 repetitions each
# 4. the same with decoding, 10 minutes at N = 8; N = 7 if it does not hold       5. series, 10 minutes at N = 5; N = 4 if not
# The clip comes from scripts/make_decode_clip.py, run beforehand. An invalid or failed run is run again once; both stay.
set -uo pipefail  # no -e: a failed run must not end the session
cd "$(dirname "$0")/.."
ENG=data/engines/rfdetr-nano_b1_op17_fp16_trt10.16.engine
REF_V1=results/v2/step1/detections_ref.json
REF_FR=results/v2/float_resize/detections_ref.json
CLIP=results/v2/decode/clip.json
IMAGE=jmc:r39.2-trt10.16-torch2.14.1
REP_S=125 LONG_S=665                     # one run of 60 s, one of 10 minutes (from the logs of the nights, + the decoder)
LIMIT_S="${V2_DECODE_LIMIT_S:-300}"      # changed by the tests only
LONG_LIMIT_S="${V2_DECODE_LIMIT_S:-960}"
TOTAL_S=$((30 + 3 * REP_S + 6 * REP_S + 2 * LONG_S))

if [ "${1:-}" = "--plan" ]; then
  echo "decoder alone, 8 streams, full speed: 30 s"
  echo "closed loop, N=1, base x3"
  echo "both options, N=8, sync, 60 s: without decoding, with, without, with, without, with"
  echo "both options, N=8, sync, 10 minutes with decoding (then N=7 if it does not hold)"
  echo "series, N=5, sync, 10 minutes (then N=4 if it does not hold)"
  echo "about $((TOTAL_S / 60)) min without retries (+ $((LONG_S / 60)) min for each N that does not hold)"
  exit 0
fi

refuse_if_dirty() {
  local d; d=$(git status --porcelain -- bench scripts docs docker "$REF_FR" "$CLIP")
  [ -z "$d" ] || { echo "REFUSED: uncommitted changes:"; echo "$d"; exit 1; }
}
refuse_if_dirty
for f in "$ENG" "$REF_V1" "$REF_FR" "$CLIP"; do [ -f "$f" ] || { echo "REFUSED: missing $f"; exit 1; }; done
python3 - "$CLIP" <<'PY' || { echo "REFUSED: the clip is missing or is not the one of $CLIP (scripts/make_decode_clip.py)"; exit 1; }
import hashlib, json, sys
c = json.load(open(sys.argv[1]))
sys.exit(hashlib.sha256(open(c["clip"], "rb").read()).hexdigest() != c["sha256"])
PY

ROOT=results/v2/decode/$(date +%Y%m%d-%H%M%S)
mkdir -p "$ROOT"
exec > >(tee -a "$ROOT/run.log") 2>&1
log() { echo "[v2decode $(date '+%F %T')] $*"; }
env_ok() {
  python3 -c "
import sys
from bench import sysinfo as s
sys.exit(not (s.clocks_snapshot()['jetson_clocks'].get('inferred_active') and s.nvpmodel()['mode'] == '25W'))"
}

# attempt <tag> <configuration> <first rep> <reps> <limit, s> <other arguments...>
# returns 0 valid, 3 finished but invalid, anything else crashed or timed out
attempt() {
  local tag=$1 cfg=$2 rep=$3 reps=$4 limit=$5 rc left opt; shift 5
  case $cfg in
    base) opt=(--ref "$REF_V1" --mode serial);;
    fr_graph) opt=(--ref "$REF_FR" --pre float_resize --cuda-graph --mode overlap);;
  esac
  if [ -n "$(docker ps -q)" ]; then log "a container is already running, not ours: not started"; docker ps; return 1; fi
  timeout -s INT -k 30 "$limit" python3 -m bench.run --kind nstream --expect-mode 25W --expect-clocks on \
    --out-root "$ROOT" --engine "$ENG" --reps "$reps" --first-rep "$rep" --tag "$tag" "${opt[@]}" "$@"
  rc=$?
  if [ $rc -ne 0 ] && [ $rc -ne 3 ]; then
    log "$tag rep$rep: rc=$rc$([ $rc -eq 124 ] || [ $rc -eq 137 ] && echo ' (time limit)')"
    # none was running before this attempt: what is left of our image was started by it, and would block the next ones
    left=$(docker ps -q --filter "ancestor=$IMAGE")
    [ -z "$left" ] || { log "stopping the container it left: $left"; docker stop -t 10 $left; }
  fi
  return $rc
}

retried=0 crashes=0 lost=()
# run_point <tag> <configuration> <rep> <limit, s> <other arguments...>: one retry; returns 0 if there is a valid result
run_point() {
  local tag=$1 cfg=$2 rep=$3 limit=$4 rc; shift 4
  attempt "$tag" "$cfg" "$rep" 1 "$limit" "$@" && { crashes=0; return 0; }
  env_ok || { log "25 W or jetson_clocks lost: STOP at $tag rep$rep"; exit 1; }
  log "$tag rep$rep: invalid or failed, one retry"
  retried=$((retried + 1))
  attempt "${tag}_retry" "$cfg" "$rep" 1 "$limit" "$@"; rc=$?
  [ $rc -eq 0 ] && { crashes=0; return 0; }
  lost+=("$tag/rep$rep")
  log "$tag rep$rep: failed twice, no valid result; going on"
  if [ $rc -eq 3 ]; then crashes=0; else crashes=$((crashes + 1)); fi
  [ $crashes -lt 3 ] || { log "3 crashed runs in a row: STOP"; exit 1; }
  return 1
}
# ten_minutes <configuration> <N> <tag> <other arguments...>: returns 0 if this N holds
ten_minutes() {
  local cfg=$1 n=$2 tag=$3; shift 3
  log "10 minutes: $tag (expected end of this run $(date -d "+$LONG_S seconds" +%H:%M))"
  run_point "$tag" "$cfg" 0 "$LONG_LIMIT_S" --n "$n" --phases sync --duration-s 600 "$@"
  python3 -m bench.v2_decode --held "$tag" --root "$ROOT"
}

n=0
until env_ok; do
  [ $((n % 60)) -eq 0 ] && log "WAITING for 25 W and jetson_clocks (sudo jetson_clocks)"
  n=$((n + 1)); sleep 5
done
refuse_if_dirty  # the wait may have been long
commit=$(git rev-parse HEAD)
log "jetson_clocks on; commit $commit; protocol sha256 $(sha256sum docs/v2_protocol.md | cut -d' ' -f1); niceness $(nice)"
log "expected end $(date -d "+$TOTAL_S seconds" +%H:%M)"

timeout -k 5 60 python3 bench/decode_load.py --max-speed --streams 8 --out "$ROOT/decoder_alone" 2> "$ROOT/decoder_alone.log" ||
  { log "the decoder does not work alone (decoder_alone.log): STOP"; exit 1; }

tag=n1_closed
args=(--n 1 --source closed)
if ! attempt $tag base 0 3 $((3 * LIMIT_S)) "${args[@]}"; then
  log "$tag invalid or failed: one retry"
  tag=${tag}_retry
  attempt $tag base 0 3 $((3 * LIMIT_S)) "${args[@]}" || { log "the closed loop fails: STOP"; exit 1; }
fi
python3 -m bench.v2_step1 --gate-closed --root "$ROOT" --closed-tag "$tag" || { log "the closed loop does not reproduce v1: STOP"; exit 1; }

for rep in 0 1 2; do
  log "N=8 rep$rep: without decoding, then with"
  run_point fr_graph_n8_sync_nodec fr_graph "$rep" "$LIMIT_S" --n 8 --phases sync
  run_point fr_graph_n8_sync_dec fr_graph "$rep" "$LIMIT_S" --n 8 --phases sync --decode-streams 8
done

for n in 8 7; do
  ten_minutes fr_graph $n fr_graph_n${n}_sync_dec_10min --decode-streams $n && { log "with decoding, N=$n holds for 10 minutes"; break; }
  log "with decoding, N=$n does not hold for 10 minutes"
done
for n in 5 4 3 2 1; do
  ten_minutes base $n serial_n${n}_sync_10min && { log "in series, N=$n holds for 10 minutes"; break; }
  log "in series, N=$n does not hold for 10 minutes (protocol, section 2)"
done

[ "$(git rev-parse HEAD)" = "$commit" ] && [ -z "$(git status --porcelain -- bench scripts docs docker)" ] ||
  log "WARNING: the code or the protocol changed during the session"
log "DONE: $retried retried, ${#lost[@]} without a valid result: ${lost[*]:-none}"
