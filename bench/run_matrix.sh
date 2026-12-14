#!/usr/bin/env bash
# Single-stream matrix: {FP32 (TF32), FP16, INT8 (Q/DQ, rest FP16)} x {trtexec GPU-only, e2e} in ONE power mode,
# then CSV summary. Host-side; meant to run in tmux (see README). Does not change the power mode.
# Usage: bench/run_matrix.sh <expected nvpmodel mode, e.g. 25W> [extra bench/run.py args...]
set -euo pipefail
cd "$(dirname "$0")/.."
MODE="${1:?expected power mode, e.g. 25W}"; shift || true
ENG=data/engines/rfdetr-nano_b1_op17
for kind in trtexec e2e; do
  for prec in fp32 fp16 int8; do
    python3 -m bench.run --kind "$kind" --engine "${ENG}_${prec}_trt10.16.engine" --expect-mode "$MODE" "$@"
  done
done
python3 -m bench.summarize
