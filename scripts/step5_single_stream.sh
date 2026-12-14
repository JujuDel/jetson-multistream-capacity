#!/usr/bin/env bash
# Step 5: single-stream measurements at 25W + COCO val2017 mAP. Host-side, run in tmux:
#   tmux -L jmc new -d -s step5 'scripts/step5_single_stream.sh 2>&1 | tee logs/step5.log'
# The script never changes clocks or power mode itself; it WAITS for the user's sudo commands:
#   phase A needs `sudo jetson_clocks` (checked: bench/run.py --expect-clocks on),
#   phase C needs `sudo jetson_clocks --restore` (default DVFS, --expect-clocks off).
# A: matrix {FP32 (TF32), FP16, INT8 (Q/DQ, rest FP16)} x {trtexec GPU-only, e2e 1080x1920 input}, jetson_clocks on
# B: mAP FP32 (eval + deploy preprocessing), gate |AP - 48.4| <= 0.5 on the eval preprocessing; if PASS FP16, INT8
# C: e2e FP16 and INT8 at default DVFS (energy comparison rows)
set -euo pipefail
cd "$(dirname "$0")/.."
MODE=25W
ENG=data/engines/rfdetr-nano_b1_op17
VAL=data/coco/val2017_dl/val2017
E2E_ARGS=(--input-hw 1080x1920 --images "$VAL/*.jpg" --limit 16)
declare -A LABEL=([fp32]="FP32 (TF32)" [fp16]="FP16" [int8]="INT8 (Q/DQ, rest FP16)")
log() { echo "[step5 $(date +%H:%M:%S)] $*"; }
clocks_active() { python3 -c "from bench import sysinfo; import sys; sys.exit(0 if sysinfo.clocks_snapshot()['jetson_clocks']['inferred_active'] else 1)"; }
wait_clocks() {  # $1 = on|off
  local want=$1 n=0
  until { [ "$want" = on ] && clocks_active; } || { [ "$want" = off ] && ! clocks_active; }; do
    [ $((n % 30)) -eq 0 ] && log "WAITING for jetson_clocks=$want ($( [ "$want" = on ] && echo 'sudo jetson_clocks' || echo 'sudo jetson_clocks --restore'))"
    n=$((n + 1)); sleep 10
  done
  log "jetson_clocks=$want detected"
}
mapeval() {  # $1 = precision, $2 = preprocess
  ./docker/run.sh python3 eval/coco_map.py --engine "${ENG}_$1_trt10.16.engine" --preprocess "$2" \
    --label "${LABEL[$1]}" --out "results/map/rfdetr-nano_$1_trt10.16_$2.json"
}

[ "$(ls "$VAL"/*.jpg | wc -l)" -eq 5000 ] || { log "val2017 incomplete in $VAL"; exit 1; }

log "phase A: matrix, jetson_clocks on"
wait_clocks on
bench/run_matrix.sh "$MODE" on "${E2E_ARGS[@]}"

log "phase B: mAP FP32"
for prep in eval deploy; do mapeval fp32 "$prep"; done
if python3 eval/gate.py --result results/map/rfdetr-nano_fp32_trt10.16_eval.json --out results/map/gate_fp32.json; then
  log "gate PASS: mAP FP16 and INT8"
  for p in fp16 int8; do for prep in eval deploy; do mapeval "$p" "$prep"; done; done
else
  log "gate FAIL (|gap| > 0.5 pt): STOP mAP, FP16/INT8 mAP not run (see results/map/gate_fp32.json)"
fi

log "phase C: e2e FP16 / INT8 at default DVFS"
wait_clocks off
for p in fp16 int8; do
  python3 -m bench.run --kind e2e --engine "${ENG}_${p}_trt10.16.engine" --expect-mode "$MODE" --expect-clocks off "${E2E_ARGS[@]}"
done
python3 -m bench.summarize
log "DONE"
