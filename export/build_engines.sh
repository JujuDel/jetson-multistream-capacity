#!/usr/bin/env bash
# Build FP32(TF32) / FP16 / INT8(Q/DQ, strongly typed) engines for RF-DETR Nano b1, sequentially (no concurrent
# GPU work, so build times are comparable). Power mode is queried on the host and recorded with each build.
set -euo pipefail
cd "$(dirname "$0")/.."
ONNX=${ONNX:-data/models/rfdetr-nano_b1_op17.onnx}
QDQ=${QDQ:-data/models/rfdetr-nano_b1_op17_int8qdq_entropy_hpfp16.onnx}
MODE=$(nvpmodel -q 2>/dev/null | head -1 | sed 's/NV Power Mode: //')
STEM=$(basename "$ONNX" .onnx)
for p in ${PRECISIONS:-fp32 fp16 int8}; do
  src=$ONNX; [ "$p" = int8 ] && src=$QDQ
  ./docker/run.sh python export/build_engine.py --onnx "$src" --precision "$p" \
      --tag "${STEM}_${p}_trt10.16" --power-mode "$MODE"
done
