#!/usr/bin/env bash
# INT8 diagnosis + recovery ablation (host-side, run in tmux; log -> results/int8_ablation/run.log):
#   tmux -L jmc new -d -s ablation 'scripts/int8_ablation.sh'
# 0. per-layer profile of the reference FP16 and INT8 engines (results/profile/), needs jetson_clocks on
# For each variant (same calibration set: 500 COCO train2017 images, seed 0):
#   A: entropy calibration, encoder output / query selection (enc_out*, enc_output*, TopK) and the final class +
#      box heads excluded from quantization (they stay in high precision = FP16)
#   B: A + max calibration
#   quantize a scratch copy (export/quantize_int8.py asserts the source sha256), strongly typed build, test-image
#   sanity check, trtexec GPU-only (3 reps, jetson_clocks asserted), per-layer profile, mAP eval + deploy.
# The reference INT8 engine and Q/DQ ONNX are never touched (sha256 checked before/after; builds refuse overwrite).
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/int8_ablation
mkdir -p "$OUT"
exec > >(tee -a "$OUT/run.log") 2>&1
MODE=25W
SRC=data/models/rfdetr-nano_b1_op17.onnx
REF_ENG=data/engines/rfdetr-nano_b1_op17_int8_trt10.16.engine
REF_QDQ=data/models/rfdetr-nano_b1_op17_int8qdq_entropy_hpfp16.onnx
EXCL=('/transformer/enc_output' '/transformer/enc_out_' '/transformer/TopK' '/class_embed/' '/bbox_embed/')
log() { echo "[ablation $(date +%H:%M:%S)] $*"; }
clocks_active() { python3 -c "from bench import sysinfo; import sys; sys.exit(0 if sysinfo.clocks_snapshot()['jetson_clocks']['inferred_active'] else 1)"; }
ref_sha() { sha256sum "$REF_ENG" "$REF_QDQ" "$SRC" | awk '{print $1}' | tr '\n' ' '; }

SHA0=$(ref_sha)
log "reference sha256 (int8 engine, int8 Q/DQ onnx, fp32 onnx): $SHA0"
n=0; until clocks_active; do
  [ $((n % 30)) -eq 0 ] && log "WAITING for jetson_clocks=on (sudo jetson_clocks)"; n=$((n + 1)); sleep 10
done
log "jetson_clocks=on detected"

log "phase 0: per-layer profile FP16 vs INT8 (reference engines)"
./docker/run.sh python3 bench/profile_layers.py --engines data/engines/rfdetr-nano_b1_op17_fp16_trt10.16.engine \
  "$REF_ENG" --out-root results/profile
column -s, -t < results/profile/compare.csv
column -s, -t < results/profile/top10.csv | cut -c1-200

variant() {  # $1 = name, $2 = calibration method, $3 = label
  local v=$1 method=$2 label=$3 vdir=$OUT/$1
  local tag=rfdetr-nano_b1_op17_int8qdq_${method}_hpfp16_exclqsh
  local eng=data/engines/${tag}_trt10.16.engine
  mkdir -p "$vdir"
  log "variant $v: quantize ($method, exclude ${EXCL[*]})"
  ./docker/run.sh python3 export/quantize_int8.py --onnx "$SRC" --method "$method" --high-precision fp16 \
    --exclude-nodes "${EXCL[@]}" --suffix _exclqsh --res-dir "$vdir"
  log "variant $v: build (strongly typed)"
  ./docker/run.sh python3 export/build_engine.py --onnx "data/models/$tag.onnx" --precision int8 \
    --tag "${tag}_trt10.16" --power-mode "$MODE" --res-dir "$vdir"
  ./docker/run.sh python3 export/verify_engine.py --engine "$eng" --out "$vdir/${tag}_trt10.16_verify.json" \
    | grep -E '"verdict"|min_iou|max_abs_score_delta' || true
  log "variant $v: trtexec GPU-only"
  python3 -m bench.run --kind trtexec --engine "$eng" --engine-record "$vdir/${tag}_trt10.16.json" \
    --label "$label" --expect-mode "$MODE" --expect-clocks on --out-root "$vdir/bench"
  python3 -m bench.summarize --root "$vdir/bench"
  ./docker/run.sh python3 bench/profile_layers.py --engines "$eng" --out-root "$vdir/profile"
  for prep in eval deploy; do
    log "variant $v: mAP $prep"
    ./docker/run.sh python3 eval/coco_map.py --engine "$eng" --preprocess "$prep" --label "$label" \
      --out "$vdir/map_$prep.json" | tail -1
  done
}

( variant A entropy "INT8 (Q/DQ, rest FP16) A: entropy, excl. enc_out/TopK/heads" ) || log "variant A FAILED"
( variant B max "INT8 (Q/DQ, rest FP16) B: max, excl. enc_out/TopK/heads" ) || log "variant B FAILED"

log "summary"
./docker/run.sh python3 eval/ablation_summary.py
column -s, -t < "$OUT/summary.csv" | cut -c1-250
SHA1=$(ref_sha)
[ "$SHA0" = "$SHA1" ] && log "reference files unchanged" || log "ERROR: reference files changed: $SHA1"
log "DONE"
