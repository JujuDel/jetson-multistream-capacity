#!/usr/bin/env bash
# v2 plan, rows 3 to 5: float_resize, CUDA graph and both in overlap (2 slots), then 10-minute runs, unattended.
# Program and rules: docs/v2_protocol.md, A14, A16 and A18. Same structure as scripts/v2_curves.sh.
#   scripts/v2_configs.sh --plan                       list the steps and the expected duration
#   tmux -L jmc new -s v2configs                       then, inside: scripts/v2_configs.sh  (it waits for sudo jetson_clocks)
#   tail -f results/v2/configs/*/run.log
# 1. base, N = 1 in closed loop: must reproduce v1, else stop      2. same with CUDA graph: else no CUDA graph tonight
# 3. base in overlap, 10 minutes at N = 6 and 7                    4. the configurations, 60 s, 3 repetitions
# 5. 10 minutes on the best configuration at N and N + 1, chosen by bench/v2_configs.py; then N - 1... if N does not hold
# float_resize runs only if its AP was accepted (A18). An invalid or failed run is run again once; both stay in results/.
# It stops if jetson_clocks or 25 W is lost, or after 3 crashed runs in a row. Do not touch bench/, scripts/ or docs/.
set -uo pipefail  # no -e: a failed run must not end the night
cd "$(dirname "$0")/.."
ENG=data/engines/rfdetr-nano_b1_op17_fp16_trt10.16.engine
REF_V1=results/v2/step1/detections_ref.json
REF_FR=results/v2/float_resize/detections_ref.json
AP=results/v2/float_resize/acceptance_ap.json
IMAGE=jmc:r39.2-trt10.16-torch2.14.1
REP_S=121 LONG_S=661                      # one run of 60 s, one of 10 minutes (from the log of the first night)
LIMIT_S="${V2_CONFIGS_LIMIT_S:-300}"      # changed by the tests only
LONG_LIMIT_S="${V2_CONFIGS_LIMIT_S:-960}"

[ -f "$AP" ] || { echo "REFUSED: missing $AP"; exit 1; }
if python3 -c "import json,sys; sys.exit(not json.load(open('$AP'))['accepted'])"; then CFGS="fr graph fr_graph"; else CFGS="graph"; fi
ns_of() { if [ "$1" = fr_graph ]; then echo 6 7 8 9; else echo 6 7 8; fi; }
points() {  # of the configurations given
  local ph c n r
  for ph in sync random; do for c in "$@"; do for n in $(ns_of "$c"); do for r in 0 1 2; do echo "$c $n $ph $r"; done; done; done; done
}
hm() { echo "$(($1 / 3600)) h $(($1 % 3600 / 60)) min"; }

if [ "${1:-}" = "--plan" ]; then
  echo "closed loop, N=1: base x3, then CUDA graph x3"
  echo "10 minutes: base N=6, base N=7"
  points $CFGS
  echo "10 minutes: best configuration at N and N+1"
  k=$(points $CFGS | wc -l)
  echo "$((k + 6)) runs of 60 s and 4 of 10 minutes, about $(hm $(((k + 6) * REP_S + 4 * LONG_S))) without retries" \
       "(+ $((LONG_S / 60)) min if N does not hold for 10 minutes)"
  exit 0
fi

refuse_if_dirty() {
  local d; d=$(git status --porcelain -- bench scripts docs docker "$AP" "$REF_FR")
  [ -z "$d" ] || { echo "REFUSED: uncommitted changes:"; echo "$d"; exit 1; }
}
refuse_if_dirty
need=("$ENG" "$REF_V1")
[ "$CFGS" = graph ] || need+=("$REF_FR")
for f in "${need[@]}"; do [ -f "$f" ] || { echo "REFUSED: missing $f"; exit 1; }; done

ROOT=results/v2/configs/$(date +%Y%m%d-%H%M%S)
mkdir -p "$ROOT"
exec > >(tee -a "$ROOT/run.log") 2>&1
log() { echo "[v2configs $(date '+%F %T')] $*"; }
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
    base) opt=(--ref "$REF_V1");;
    fr) opt=(--ref "$REF_FR" --pre float_resize);;
    graph) opt=(--ref "$REF_V1" --cuda-graph);;
    fr_graph) opt=(--ref "$REF_FR" --pre float_resize --cuda-graph);;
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
# closed <tag> <configuration> <gate arguments...>: 3 repetitions at N = 1 in closed loop, one retry, then the gate
closed() {
  local tag=$1 cfg=$2; shift 2
  local args=(--n 1 --mode serial --source closed)
  if ! attempt "$tag" "$cfg" 0 3 $((3 * LIMIT_S)) "${args[@]}"; then
    log "$tag invalid or failed: one retry"
    tag=${tag}_retry
    attempt "$tag" "$cfg" 0 3 $((3 * LIMIT_S)) "${args[@]}" || return 1
  fi
  python3 -m "$@" --root "$ROOT" --closed-tag "$tag"
}
ten_minutes() {  # <configuration> <N>
  log "10 minutes: $1 N=$2 sync (expected end of this run $(date -d "+$LONG_S seconds" +%H:%M))"
  run_point "$1_n$2_sync_10min" "$1" 0 "$LONG_LIMIT_S" --n "$2" --mode overlap --phases sync --duration-s 600
}

n=0
until env_ok; do
  [ $((n % 60)) -eq 0 ] && log "WAITING for 25 W and jetson_clocks (sudo jetson_clocks)"
  n=$((n + 1)); sleep 5
done
refuse_if_dirty  # the wait may have been long
commit=$(git rev-parse HEAD)
log "jetson_clocks on; commit $commit; protocol sha256 $(sha256sum docs/v2_protocol.md | cut -d' ' -f1); configurations: $CFGS"

closed n1_closed base bench.v2_step1 --gate-closed || { log "the closed loop fails or does not reproduce v1: STOP"; exit 1; }
if ! closed graph_n1_closed graph bench.v2_configs --gate-graph; then
  env_ok || { log "25 W or jetson_clocks lost: STOP"; exit 1; }
  if [ "$CFGS" = graph ]; then CFGS=""; else CFGS="fr"; fi
  log "CUDA graph refused (A14): configurations left: ${CFGS:-none}"
fi
mapfile -t todo < <([ -z "$CFGS" ] || points $CFGS)
total=${#todo[@]}
log "expected end $(date -d "+$((total * REP_S + (total ? 4 : 2) * LONG_S)) seconds" +%H:%M)"

ten_minutes base 6
ten_minutes base 7

i=0
for p in "${todo[@]}"; do
  read -r cfg n phases rep <<<"$p"
  log "$((++i))/$total $cfg N=$n $phases rep$rep (expected end $(date -d "+$(((total - i + 1) * REP_S + 2 * LONG_S)) seconds" +%H:%M))"
  run_point "${cfg}_n${n}_${phases}" "$cfg" "$rep" "$LIMIT_S" --n "$n" --mode overlap --phases "$phases"
done

best=$([ "$total" -eq 0 ] || python3 -m bench.v2_configs --choose --root "$ROOT")
read -r cfg n <<<"$best"
if [ -z "${n:-}" ]; then
  log "no configuration to run for 10 minutes (choice: ${best:-none})"
else
  log "10-minute runs: $cfg at N=$n and N=$((n + 1)) (rule of A16)"
  ten_minutes "$cfg" "$n"
  ten_minutes "$cfg" $((n + 1))
  while ! python3 -m bench.v2_configs --held "$cfg" "$n" --root "$ROOT"; do
    n=$((n - 1))
    [ $n -ge 1 ] || break
    log "N=$((n + 1)) did not hold for 10 minutes: N=$n (protocol, section 2)"
    ten_minutes "$cfg" "$n"
  done
fi

[ "$(git rev-parse HEAD)" = "$commit" ] && [ -z "$(git status --porcelain -- bench scripts docs docker)" ] ||
  log "WARNING: the code or the protocol changed during the session"
log "DONE: $total runs of 60 s, $retried retried, ${#lost[@]} without a valid result: ${lost[*]:-none}"
