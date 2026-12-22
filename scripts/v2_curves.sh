#!/usr/bin/env bash
# v2 plan, rows 1 and 2: p99 vs N, serial then overlap (2 slots), N = 1 to 8, unattended (docs/v2_protocol.md, A10).
#   scripts/v2_curves.sh --plan                                  list the repetitions and the expected duration
#   tmux -L jmc new -d -s v2curves scripts/v2_curves.sh          then: sudo jetson_clocks (the script waits for it)
#   tail -f results/v2/curves/*/run.log
# 25 W, host side, about 3 h 20: 3 repetitions in closed loop (must reproduce v1, else stop), then 96 of 60 s.
# - One bench.run call per repetition, with a time limit: a crash or a hang costs one repetition, not the night.
# - An invalid or failed repetition is run again once, tag *_retry; both stay in results/. An N that is not served is a
#   result: the script goes on.
# - It stops if the closed loop fails, if jetson_clocks or 25 W is lost, or after 3 crashed repetitions in a row.
# Each launch has its own folder. Do not touch bench/, scripts/ or docs/ until it ends.
set -uo pipefail  # no -e: a failed repetition must not end the night
cd "$(dirname "$0")/.."
ENG=data/engines/rfdetr-nano_b1_op17_fp16_trt10.16.engine
REF=results/v2/step1/detections_ref.json
IMAGE=jmc:r39.2-trt10.16-torch2.14.1
REP_S=119                              # one repetition, from results/v2/step1/run_n1.log
LIMIT_S="${V2_CURVES_LIMIT_S:-300}"    # changed by the tests only

points=()
for mode in serial overlap; do for phases in sync random; do for n in 1 2 3 4 5 6 7 8; do for rep in 0 1 2; do
  points+=("$mode $n $phases $rep")
done; done; done; done
total=${#points[@]}

if [ "${1:-}" = "--plan" ]; then
  echo "closed loop: 3 repetitions"
  printf '%s\n' "${points[@]}"
  s=$(((total + 3) * REP_S)); echo "$((total + 3)) repetitions, about $((s / 3600)) h $((s % 3600 / 60)) min without retries"
  exit 0
fi

refuse_if_dirty() {
  local d; d=$(git status --porcelain -- bench scripts docs)
  [ -z "$d" ] || { echo "REFUSED: uncommitted changes in bench/, scripts/ or docs/:"; echo "$d"; exit 1; }
}
refuse_if_dirty
for f in "$ENG" "$REF"; do [ -f "$f" ] || { echo "REFUSED: missing $f"; exit 1; }; done

ROOT=results/v2/curves/$(date +%Y%m%d-%H%M%S)
mkdir -p "$ROOT"
exec > >(tee -a "$ROOT/run.log") 2>&1
log() { echo "[v2curves $(date '+%F %T')] $*"; }
env_ok() {
  python3 -c "
import sys
from bench import sysinfo as s
sys.exit(not (s.clocks_snapshot()['jetson_clocks'].get('inferred_active') and s.nvpmodel()['mode'] == '25W'))"
}

# attempt <tag> <first rep> <reps> <worker args...>: 0 valid, 3 finished but invalid, anything else crashed or timed out
attempt() {
  local tag=$1 rep=$2 reps=$3 rc left; shift 3
  if [ -n "$(docker ps -q)" ]; then log "a container is already running, not ours: not started"; docker ps; return 1; fi
  timeout -s INT -k 30 $((LIMIT_S * reps)) python3 -m bench.run --kind nstream --expect-mode 25W --expect-clocks on \
    --out-root "$ROOT" --engine "$ENG" --ref "$REF" --reps "$reps" --first-rep "$rep" --tag "$tag" "$@"
  rc=$?
  if [ $rc -ne 0 ] && [ $rc -ne 3 ]; then
    log "$tag rep$rep: rc=$rc$([ $rc -eq 124 ] || [ $rc -eq 137 ] && echo ' (time limit)')"
    # none was running before this attempt: what is left of our image was started by it, and would block the next ones
    left=$(docker ps -q --filter "ancestor=$IMAGE")
    [ -z "$left" ] || { log "stopping the container it left: $left"; docker stop -t 10 $left; }
  fi
  return $rc
}

n=0
until env_ok; do
  [ $((n % 60)) -eq 0 ] && log "WAITING for 25 W and jetson_clocks (sudo jetson_clocks)"
  n=$((n + 1)); sleep 5
done
refuse_if_dirty  # the wait may have been long
commit=$(git rev-parse HEAD)
log "jetson_clocks on; commit $commit; protocol sha256 $(sha256sum docs/v2_protocol.md | cut -d' ' -f1)"

closed=n1_closed
if ! attempt $closed 0 3 --n 1 --mode serial --source closed; then
  closed=n1_closed_retry
  log "closed loop invalid or failed: one retry"
  attempt $closed 0 3 --n 1 --mode serial --source closed || { log "closed loop failed twice: STOP"; exit 1; }
fi
python3 -m bench.v2_step1 --gate-closed --root "$ROOT" --closed-tag $closed || { log "closed loop does not reproduce v1: STOP"; exit 1; }

t0=$(date +%s) i=0 retried=0 crashes=0 lost=()
for p in "${points[@]}"; do
  read -r mode n phases rep <<<"$p"
  i=$((i + 1))
  left_s=$(((i > 1 ? ($(date +%s) - t0) / (i - 1) : REP_S) * (total - i + 1)))
  log "$i/$total $mode N=$n $phases rep$rep (expected end $(date -d "+$left_s seconds" +%H:%M))"
  tag=${mode}_n${n}_${phases}
  args=(--n "$n" --mode "$mode" --phases "$phases")
  attempt "$tag" "$rep" 1 "${args[@]}" && { crashes=0; continue; }
  env_ok || { log "25 W or jetson_clocks lost: STOP at $p"; exit 1; }
  log "$tag rep$rep: invalid or failed, one retry"
  retried=$((retried + 1))
  attempt "${tag}_retry" "$rep" 1 "${args[@]}"; rc=$?
  [ $rc -eq 0 ] && { crashes=0; continue; }
  lost+=("$tag/rep$rep")
  log "$tag rep$rep: failed twice, no valid result; going on"
  if [ $rc -eq 3 ]; then crashes=0; else crashes=$((crashes + 1)); fi
  [ $crashes -lt 3 ] || { log "3 crashed repetitions in a row: STOP"; exit 1; }
done

[ "$(git rev-parse HEAD)" = "$commit" ] && [ -z "$(git status --porcelain -- bench scripts docs)" ] ||
  log "WARNING: the code or the protocol changed during the session"
log "DONE: $total repetitions, $retried retried, ${#lost[@]} without a valid result: ${lost[*]:-none}"
