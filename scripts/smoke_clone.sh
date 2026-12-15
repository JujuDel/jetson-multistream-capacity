#!/usr/bin/env bash
# Smoke test of the reproduction steps on a clean clone of HEAD (no calibration, no measurement):
# build the image under a SEPARATE tag (jmc:smoke-<date>, never the measurement tag), download the COCO annotations
# and the export trace image, export the ONNX and compare its sha256 with results/export/rfdetr-nano_b1_op17.json.
# Usage: scripts/smoke_clone.sh [--keep]     (the clone lives in a fresh mktemp dir, removed unless --keep)
# The smoke image is left in place (docker image rm jmc:smoke-<date> to remove it).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
KEEP=0; [ "${1:-}" = --keep ] && KEEP=1
export SMOKE=1
export JMC_IMAGE="jmc:smoke-$(date +%Y%m%d-%H%M)"
DIR="$(mktemp -d /tmp/jmc_smoke.XXXXXX)"
log() { echo "[smoke $(date +%H:%M:%S)] $*"; }
cleanup() { [ "$KEEP" = 1 ] && log "kept $DIR" || rm -rf "$DIR"; }
trap cleanup EXIT

git clone -q "$REPO" "$DIR"
cd "$DIR"
log "clone of $(git rev-parse --short HEAD) in $DIR; image tag $JMC_IMAGE"
MEAS_ID_BEFORE=$(docker image inspect -f '{{.Id}}' jmc:r39.2-trt10.16-torch2.14.1 2>/dev/null || echo none)

docker/build.sh "$JMC_IMAGE"

COCO=http://images.cocodataset.org
mkdir -p data/coco data/samples
curl -fsSL --retry 5 --retry-delay 15 -o data/coco/annotations_trainval2017.zip $COCO/annotations/annotations_trainval2017.zip
unzip -q data/coco/annotations_trainval2017.zip -d data/coco
curl -fsSL --retry 5 --retry-delay 15 -o data/samples/000000039769.jpg $COCO/val2017/000000039769.jpg

./docker/run.sh python3 export/export_onnx.py > /dev/null
want=$(python3 -c "import json; print(json.load(open('results/export/rfdetr-nano_b1_op17.json'))['onnx_sha256'])")
got=$(sha256sum data/models/rfdetr-nano_b1_op17.onnx | cut -d' ' -f1)
MEAS_ID_AFTER=$(docker image inspect -f '{{.Id}}' jmc:r39.2-trt10.16-torch2.14.1 2>/dev/null || echo none)
[ "$MEAS_ID_BEFORE" = "$MEAS_ID_AFTER" ] || { log "ERROR: measurement tag moved ($MEAS_ID_BEFORE -> $MEAS_ID_AFTER)"; exit 2; }
if [ "$got" = "$want" ]; then log "PASS: ONNX sha256 $got identical; measurement tag untouched"; else
  log "FAIL: ONNX sha256 $got != $want"; exit 1; fi
