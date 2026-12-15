#!/usr/bin/env bash
# Control run WITHOUT VS Code / agent on the host: FP16 trtexec + FP16 e2e (3 reps, jetson_clocks on, 25W),
# same settings as step 5, then a comparison with the step-5 FP16 runs (threshold 2 %).
# Launch over plain SSH (VS Code closed), after `sudo jetson_clocks`:
#   tmux -L jmc new -d -s control 'scripts/control_headless.sh'      # log: logs/control_headless.log
# Refuses to run if a VS Code server or node/claude agent process is present (override: FORCE=1).
# Optional argument = run tag and output name (default: headless -> control_headless_vs_step5.csv).
#   scripts/control_headless.sh rebuilt   -> runs tagged _rebuilt, results/bench/control_rebuilt_vs_main.csv
#   (control of the image rebuilt from the same pinned base and lock file, against the main-matrix FP16 runs)
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs
exec > >(tee -a logs/control_headless.log) 2>&1
MODE=25W
ENG=data/engines/rfdetr-nano_b1_op17_fp16_trt10.16.engine
VAL=data/coco/val2017_dl/val2017
E2E_ARGS=(--input-hw 1080x1920 --images "$VAL/*.jpg" --limit 16)   # identical to scripts/step5_single_stream.sh
REF_TRTEXEC=20261214-142429_25W_jc_fp16_trtexec                   # step 5 FP16 runs (results/bench/)
REF_E2E=20261214-144111_25W_jc_fp16_e2e
TAG="${1:-headless}"
case "$TAG" in
  headless) OUT=results/bench/control_headless_vs_step5.csv ;;
  rebuilt)  OUT=results/bench/control_rebuilt_vs_main.csv ;;
  *) echo "unknown control tag: $TAG (headless|rebuilt)" >&2; exit 1 ;;
esac
log() { echo "[control $(date +%H:%M:%S)] $*"; }

python3 - <<'PY' || { [ "${FORCE:-0}" = 1 ] && log "FORCE=1: continuing despite host activity"; } || exit 1
import json, sys
from bench import sysinfo
a = sysinfo.host_activity()
print(json.dumps({k: a[k] for k in ("loadavg", "cpu_busy_pct_all_cores", "vscode_server", "agent_node_or_claude")}))
if a["vscode_server"]["present"] or a["agent_node_or_claude"]["present"]:
    print("[control] VS Code server or node/claude agent present: close them (or FORCE=1)", file=sys.stderr)
    sys.exit(1)
PY

run() {  # prints the run id
  python3 -m bench.run "$@" --expect-mode "$MODE" --expect-clocks on --tag "$TAG" | tee /dev/stderr \
    | sed -n 's|^\[bench\] done: results/bench/||p'
}
log "FP16 trtexec"
CTL_TRTEXEC=$(run --kind trtexec --engine "$ENG")
log "FP16 e2e"
CTL_E2E=$(run --kind e2e --engine "$ENG" "${E2E_ARGS[@]}")
python3 -m bench.summarize
log "comparison with the main-matrix FP16 runs (threshold 2 %)"
python3 bench/compare_runs.py --pairs "$REF_TRTEXEC:$CTL_TRTEXEC" "$REF_E2E:$CTL_E2E" --threshold-pct 2 \
  --out "$OUT"
log "DONE: $OUT"
