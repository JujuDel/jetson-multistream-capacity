#!/usr/bin/env bash
# INT8 (Q/DQ, rest FP16) against its own FP16 base (strongly typed), in alternation: 3 rounds of one repetition each, with
# CUDA graph (docs/v2_protocol.md, section 7, A9). 25 W, jetson_clocks on. About 11 min, host side, in tmux:
#   tmux -L jmc new -d -s v2ab 'scripts/v2_int8_vs_base.sh'     log: results/v2/int8_vs_base/run.log
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/v2/int8_vs_base
mkdir -p $OUT
exec > >(tee -a $OUT/run.log) 2>&1
T=rfdetr-nano_b1_op17
trt() { python3 -m bench.run --kind trtexec --expect-mode 25W --expect-clocks on --reps 1 --out-root $OUT "$@"; }
for i in 1 2 3; do
  trt --tag "round$i" --engine "data/engines/${T}_int8_trt10.16.engine"
  trt --tag "round$i" --engine "data/engines/${T}_fp16st_trt10.16.engine" --engine-record "results/v2/engines/${T}_fp16st_trt10.16.json"
done
python3 -m bench.summarize --root $OUT
echo "[v2ab $(date '+%F %T')] DONE"
