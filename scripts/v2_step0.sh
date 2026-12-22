#!/usr/bin/env bash
# v2 step 0 measurements (docs/v2_protocol.md, section 6), 25 W, jetson_clocks on, 3 x 60 s per run. Host-side, in tmux:
#   tmux -L jmc new -d -s v2step0 'scripts/v2_step0.sh'     log: results/v2/step0/run.log
# Needs `sudo jetson_clocks` from the user (it waits for it) and the strongly typed FP16 engine already built:
#   ./docker/run.sh python3 export/convert_fp16.py
#   ./docker/run.sh python3 export/build_engine.py --onnx data/models/rfdetr-nano_b1_op17_fp16explicit.onnx \
#     --precision fp16st --tag rfdetr-nano_b1_op17_fp16st_trt10.16 --power-mode 25W --res-dir results/v2/engines
# Order: FP16 + CUDA graph witness (gate: within 2 % of v1, else stop), FP16 and INT8 without CUDA graph, strongly typed
# FP16 with CUDA graph, its per-layer profile, verdicts.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/v2/step0
exec > >(tee -a results/v2/step0/run.log) 2>&1
MODE=25W
ENG=data/engines/rfdetr-nano_b1_op17
ST=rfdetr-nano_b1_op17_fp16st_trt10.16
log() { echo "[v2step0 $(date '+%F %T')] $*"; }
clocks_active() { python3 -c "from bench import sysinfo; import sys; sys.exit(0 if sysinfo.clocks_snapshot()['jetson_clocks']['inferred_active'] else 1)"; }
trt() { python3 -m bench.run --kind trtexec --expect-mode "$MODE" --expect-clocks on --out-root results/v2/bench "$@"; }

[ -f "data/engines/$ST.engine" ] || { log "missing data/engines/$ST.engine (see header)"; exit 1; }
n=0
until clocks_active; do
  [ $((n % 30)) -eq 0 ] && log "WAITING for jetson_clocks (sudo jetson_clocks)"
  n=$((n + 1)); sleep 5
done
log "jetson_clocks on"
log "protocol sha256 before the first measurement: $(sha256sum docs/v2_protocol.md)"

trt --engine "${ENG}_fp16_trt10.16.engine" --tag witness
python3 -m bench.v2_step0 --gate-witness || { log "witness gate FAILED: stop"; exit 1; }
trt --engine "${ENG}_fp16_trt10.16.engine" --tag nograph --label "FP16, no CUDA graph" --no-cuda-graph
trt --engine "${ENG}_int8_trt10.16.engine" --tag nograph --label "INT8 (Q/DQ, rest FP16), no CUDA graph" --no-cuda-graph
trt --engine "data/engines/$ST.engine" --engine-record "results/v2/engines/$ST.json"
log "per-layer profile"
./docker/run.sh python3 bench/profile_layers.py --engines "data/engines/$ST.engine" --out-root results/v2/profile
python3 -m bench.summarize --root results/v2/bench
python3 -m bench.v2_step0
log "DONE"
