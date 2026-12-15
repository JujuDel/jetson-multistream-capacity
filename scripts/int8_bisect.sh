#!/usr/bin/env bash
# INT8 bisection (same protocol as scripts/int8_ablation.sh: scratch-copy quantization with source sha check,
# entropy calibration, same 500-image calibration set, strongly typed build, test-image sanity, trtexec GPU-only
# 3 reps with jetson_clocks asserted, per-layer profile, mAP eval + deploy). Log: results/int8_ablation/run_bisect.log
#   tmux -L jmc new -d -s bisect 'scripts/int8_bisect.sh'
#   C: only backbone (+ projector) quantized: every node outside /backbone/ excluded
#      (transformer/decoder, enc_out, TopK, heads, top-level box decode)
#   D: only transformer/decoder quantized: everything outside /transformer/ excluded (backbone, projector, heads)
#      plus enc_out / enc_output / TopK
# D runs only if, after C, now + C's measured duration <= DEADLINE (default 12:15 today).
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=results/int8_ablation
mkdir -p "$OUT"
exec > >(tee -a "$OUT/run_bisect.log") 2>&1
MODE=25W
SRC=data/models/rfdetr-nano_b1_op17.onnx
REF_ENG=data/engines/rfdetr-nano_b1_op17_int8_trt10.16.engine
REF_QDQ=data/models/rfdetr-nano_b1_op17_int8qdq_entropy_hpfp16.onnx
DEADLINE=${DEADLINE:-12:15}
EXCL_C=('(?!/backbone/)')
EXCL_D=('(?!/transformer/)' '/transformer/enc_output' '/transformer/enc_out_' '/transformer/TopK')
log() { echo "[bisect $(date +%H:%M:%S)] $*"; }
clocks_active() { python3 -c "from bench import sysinfo; import sys; sys.exit(0 if sysinfo.clocks_snapshot()['jetson_clocks']['inferred_active'] else 1)"; }
ref_sha() { sha256sum "$REF_ENG" "$REF_QDQ" "$SRC" | awk '{print $1}' | tr '\n' ' '; }

SHA0=$(ref_sha)
log "reference sha256 (int8 engine, int8 Q/DQ onnx, fp32 onnx): $SHA0"
clocks_active || { log "jetson_clocks not active: run sudo jetson_clocks first"; exit 1; }

variant() {  # $1 = name, $2 = label, rest = exclusion patterns
  local v=$1 label=$2; shift 2
  local vdir=$OUT/$v tag=rfdetr-nano_b1_op17_int8qdq_entropy_hpfp16_bis$v
  local eng=data/engines/${tag}_trt10.16.engine
  mkdir -p "$vdir"
  log "variant $v: quantize (entropy, exclude $*)"
  ./docker/run.sh python3 export/quantize_int8.py --onnx "$SRC" --method entropy --high-precision fp16 \
    --exclude-nodes "$@" --suffix "_bis$v" --res-dir "$vdir"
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

t0=$(date +%s)
( variant C "INT8 (Q/DQ, rest FP16) C: backbone+projector only" "${EXCL_C[@]}" ) || log "variant C FAILED"
dur=$(( $(date +%s) - t0 ))
eta=$(( $(date +%s) + dur ))
log "variant C took $((dur / 60)) min; D would end at $(date -d @$eta +%H:%M) (deadline $DEADLINE)"
if [ "$eta" -le "$(date -d "$DEADLINE" +%s)" ]; then
  ( variant D "INT8 (Q/DQ, rest FP16) D: transformer/decoder only" "${EXCL_D[@]}" ) || log "variant D FAILED"
else
  log "variant D SKIPPED: estimated end after $DEADLINE"
fi

log "summary"
./docker/run.sh python3 eval/ablation_summary.py > /dev/null
column -s, -t < "$OUT/summary.csv" | cut -c1-250
SHA1=$(ref_sha)
[ "$SHA0" = "$SHA1" ] && log "reference files unchanged" || log "ERROR: reference files changed: $SHA1"
log "DONE"
