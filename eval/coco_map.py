"""COCO val2017 bbox mAP of a TensorRT engine with pycocotools (runs in the container).

Two preprocessing variants, because rfdetr itself uses two different ones:
  eval    = rfdetr validation transform (make_coco_transforms_square_div_64("val", 384)): PIL bilinear resize on
            uint8 (PIL always antialiases) -> ToImage -> ToDtype(scale) -> Normalize. This is what produced the
            published COCO numbers; used for the cross-check against Roboflow's figure.
  deploy  = our end-to-end pipeline (bench/worker_e2e.py Pipeline, identical to rfdetr predict()/make_infer_image):
            tensor resize WITHOUT antialias on the GPU. This is the accuracy of what the benchmark measures.
  deploy_float_resize = deploy with the resize before the normalization (v2: bench/slot_pipeline.py, same maths).
  deploy_noise = deploy plus uniform noise of 1e-6 on the engine input: how far such a change moves the AP.
All: images decoded with PIL .convert("RGB") (no EXIF transpose: COCO boxes refer to the stored pixel grid),
post-processing = bench/rfdetr_io.postprocess (sigmoid, top-300 over 300x91, boxes clamped to the image, like
rfdetr PostProcess), category id = label index (91-way COCO id space), standard COCOeval (maxDets 1/10/100).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.sysinfo import container_metadata  # noqa: E402
from bench.input_sensitivity import noisy  # noqa: E402
from bench.slot_pipeline import SlotPipeline  # noqa: E402
from bench.worker_e2e import Pipeline  # noqa: E402

STAT_NAMES = ["AP", "AP50", "AP75", "AP_small", "AP_medium", "AP_large",
              "AR1", "AR10", "AR100", "AR_small", "AR_medium", "AR_large"]
PREPROCESS = {
    "eval": "rfdetr val transform: PIL bilinear resize 384x384 on uint8 (antialiased) -> ToImage -> ToDtype(scale) "
            "-> ImageNet Normalize (CPU), as used for rfdetr's published COCO numbers",
    "deploy": "bench/worker_e2e.py GPU pipeline = rfdetr predict(): uint8 -> float [0,1] -> tensor bilinear resize "
              "384x384 antialias=False -> ImageNet Normalize (GPU)",
    "deploy_float_resize": "bench/slot_pipeline.py, pre=float_resize: uint8 -> float -> tensor bilinear resize 384x384 "
                           "antialias=False -> one fused affine for [0,1] and ImageNet Normalize (GPU)",
    "deploy_noise": "deploy, plus uniform noise in [-1e-6, 1e-6] on the engine input (seed 0)",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--preprocess", required=True, choices=PREPROCESS)
    ap.add_argument("--images", default="data/coco/val2017_dl/val2017")
    ap.add_argument("--ann", default="data/coco/annotations/instances_val2017.json")
    ap.add_argument("--limit", type=int, default=0, help="first N image ids (0 = all 5000)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--label", required=True, help="table label, e.g. 'FP32 (TF32)'")
    ap.add_argument("--out", required=True, help="results JSON path")
    args = ap.parse_args()

    from PIL import Image
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt = COCO(args.ann)
    img_ids = sorted(gt.getImgIds())
    if args.limit:
        img_ids = img_ids[: args.limit]
    infos = gt.loadImgs(img_ids)

    if args.preprocess == "deploy_float_resize":
        pipe = SlotPipeline(args.engine, [np.zeros((2048, 2048, 3), np.uint8)], 1, None, 300, "float_resize")
    else:
        pipe = Pipeline(args.engine, (2048, 2048), threshold=None, num_select=300)
    detect = {"eval": lambda x, hw: pipe.run_tensor(x, hw), "deploy": lambda x, _: pipe(x)[0],
              "deploy_float_resize": lambda x, _: pipe.one(x), "deploy_noise": lambda x, _: noisy(pipe, x, 1e-6, gen)}[args.preprocess]
    gen = torch.Generator("cuda").manual_seed(0)
    if args.preprocess == "eval":
        from rfdetr.datasets.coco import make_coco_transforms_square_div_64
        tf = make_coco_transforms_square_div_64("val", pipe.in_hw[0])

    def load(info: dict):
        img = Image.open(Path(args.images) / info["file_name"]).convert("RGB")
        hw = (img.height, img.width)
        if args.preprocess == "eval":
            tgt = {"boxes": torch.zeros((0, 4)), "labels": torch.zeros((0,), dtype=torch.int64),
                   "orig_size": torch.tensor(hw), "size": torch.tensor(hw), "image_id": torch.tensor(info["id"])}
            x, _ = tf(img, tgt)
            return info["id"], hw, x
        return info["id"], hw, np.ascontiguousarray(np.asarray(img, dtype=np.uint8))

    rows = []
    t0 = time.time()
    chunk = 64  # bounded prefetch: decoded tensors are 1.7 MB each
    with ThreadPoolExecutor(args.workers) as ex:
        for c in range(0, len(infos), chunk):
            for img_id, hw, payload in ex.map(load, infos[c: c + chunk]):
                d = detect(payload, hw)
                b = d["boxes"]
                rows.append(np.column_stack([np.full(len(b), img_id), b[:, 0], b[:, 1], b[:, 2] - b[:, 0],
                                             b[:, 3] - b[:, 1], d["scores"], d["labels"]]).astype(np.float64))
            if (c // chunk) % 10 == 0:
                print(f"[map] {c + len(infos[c: c + chunk])}/{len(infos)} images, {time.time() - t0:.0f} s", flush=True)
    t_infer = time.time() - t0
    dets = np.concatenate(rows)
    del pipe
    torch.cuda.empty_cache()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    det_dir = Path("data/map")
    det_dir.mkdir(parents=True, exist_ok=True)
    det_path = det_dir / f"{out.stem}.dets.npy.gz"
    with gzip.open(det_path, "wb") as f:
        np.save(f, dets)

    t1 = time.time()
    dt = gt.loadRes(dets)
    ev = COCOeval(gt, dt, "bbox")
    ev.params.imgIds = img_ids
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    t_eval = time.time() - t1

    res = {
        "label": args.label,
        "engine": args.engine,
        "engine_sha256": hashlib.sha256(Path(args.engine).read_bytes()).hexdigest(),
        "preprocess": args.preprocess,
        "preprocess_definition": PREPROCESS[args.preprocess],
        "postprocess": "sigmoid, top-300 over 300x91 (no score threshold), cxcywh->xyxy, clamp to image, "
                       "category_id = label index",
        "decode": "PIL Image.open().convert('RGB'), no EXIF transpose",
        "annotations": args.ann,
        "n_images": len(img_ids),
        "n_detections": int(len(dets)),
        "detections_file": str(det_path),
        "detections_sha256": hashlib.sha256(det_path.read_bytes()).hexdigest(),
        "coco_stats": dict(zip(STAT_NAMES, [float(v) for v in ev.stats])),
        "AP_pct": round(100 * float(ev.stats[0]), 2),
        "seconds_inference": round(t_infer, 1),
        "seconds_cocoeval": round(t_eval, 1),
        "container": container_metadata(),
    }
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ("label", "preprocess", "n_images", "AP_pct")}))


if __name__ == "__main__":
    main()
