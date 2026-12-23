"""Is float_resize acceptable? docs/v2_protocol.md.

  --detections   A13: the 16 benchmark images, v1 against float_resize, one image in flight (container) -> acceptance.json.
                 It failed: the tolerances were badly chosen (bench/input_sensitivity.py). The record of the failure stays
  --verdict      A18, written before the AP was read: COCO AP alone (eval/coco_map.py --preprocess deploy_float_resize)
                 -> acceptance_ap.json; exits 1 if float_resize is refused
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
SCORE_TOL, BOX_TOL_PX = 0.005, 0.5  # A13
AP_RANGE = (47.95, 48.15)  # A18: within 0.1 point of v1 FP16, same mode ("deploy")
AP_V1, AP_NEW = "results/map/rfdetr-nano_fp16_trt10.16_deploy.json", "rfdetr-nano_fp16_trt10.16_deploy_float_resize.json"


def pair(a: dict, b: dict) -> dict:
    """One-to-one pairs with the same label, closest boxes first. Differences are over the pairs."""
    na, nb = len(a["scores"]), len(b["scores"])
    d = sorted((max(abs(float(x) - float(y)) for x, y in zip(a["boxes"][i], b["boxes"][j])), i, j)
               for i in range(na) for j in range(nb) if a["labels"][i] == b["labels"][j])
    ia, ib, box, score = set(), set(), 0.0, 0.0
    for px, i, j in d:
        if i not in ia and j not in ib:
            ia.add(i)
            ib.add(j)
            box, score = max(box, px), max(score, abs(float(a["scores"][i]) - float(b["scores"][j])))
    ok = na == nb == len(ia) and score <= SCORE_TOL and box <= BOX_TOL_PX
    return {"n_v1": na, "n_new": nb, "n_paired": len(ia), "max_score_diff": score, "max_box_diff_px": box, "ok": ok}


def detections(a: argparse.Namespace) -> dict:
    import numpy as np

    from bench.slot_pipeline import SlotPipeline
    from bench.worker_e2e import Pipeline, load_images

    imgs, paths = load_images(a.images, 16, (1080, 1920))
    v1 = Pipeline(a.engine, (1080, 1920), 0.5, 300)
    new = SlotPipeline(a.engine, imgs, 1, 0.5, 300, "float_resize")
    rows = []
    for p, im in zip(paths, imgs):
        x, xi = v1(im)[0], v1.d_in[0].clone()
        y = new.one(im)
        rows.append({"file": Path(p).name, "max_engine_input_diff": float((new.d_in[0] - xi).abs().max()),
                     "bit_identical": SlotPipeline.digest(x) == SlotPipeline.digest(y), **pair(x, y),
                     "closest_score_to_threshold": float(np.abs(x["scores"] - 0.5).min()) if len(x["scores"]) else None})
    return {"images": rows, "ok": all(r["ok"] for r in rows)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detections", action="store_true")
    ap.add_argument("--verdict", action="store_true")
    ap.add_argument("--engine", default="data/engines/rfdetr-nano_b1_op17_fp16_trt10.16.engine")
    ap.add_argument("--images", default="data/coco/val2017_dl/val2017/*.jpg")
    ap.add_argument("--out", type=Path, default=Path("results/v2/float_resize"))
    a = ap.parse_args()
    if a.detections == a.verdict:
        ap.error("--detections or --verdict")
    a.out.mkdir(parents=True, exist_ok=True)
    protocol = {"protocol_sha256": hashlib.sha256(Path("docs/v2_protocol.md").read_bytes()).hexdigest()}
    if a.detections:
        rec = {"rule": "docs/v2_protocol.md, A13", **protocol,
               "started": time.strftime("%Y-%m-%d %H:%M:%S"), "engine": a.engine,
               "limits": {"score": SCORE_TOL, "box_px": BOX_TOL_PX}, "detections": detections(a)}
        d = rec["detections"]["images"]
        print(f"detections: ok={rec['detections']['ok']}, {sum(r['bit_identical'] for r in d)}/16 bit-identical, {sum(r['n_v1'] for r in d)} v1 "
              f"and {sum(r['n_new'] for r in d)} new detections, max score diff {max(r['max_score_diff'] for r in d):.2e}, max box diff "
              f"{max(r['max_box_diff_px'] for r in d):.2e} px, max input diff {max(r['max_engine_input_diff'] for r in d):.2e}")
        (a.out / "acceptance.json").write_text(json.dumps(rec, indent=1))
        return
    v1, new = (json.loads(p.read_text()) for p in (Path(AP_V1), a.out / AP_NEW))
    if any(v1[k] != new[k] for k in ("n_images", "engine_sha256", "annotations", "postprocess", "decode")) or new["n_images"] != 5000:
        raise SystemExit("the two AP were not computed on the same images, engine and post-processing")
    x, y = (100 * r["coco_stats"]["AP"] for r in (v1, new))
    ok = AP_RANGE[0] <= y <= AP_RANGE[1]
    (a.out / "acceptance_ap.json").write_text(json.dumps(
        {"rule": "docs/v2_protocol.md, A18", **protocol, "ap_range": AP_RANGE, "ap_v1_deploy": x, "ap_float_resize_deploy": y,
         "diff_points": y - x, "accepted": ok, "sources": [AP_V1, str(a.out / AP_NEW)]}, indent=1))
    print(f"COCO AP {x:.3f} -> {y:.3f} ({y - x:+.3f} point), accepted between {AP_RANGE[0]} and {AP_RANGE[1]}: "
          f"float_resize {'ACCEPTED' if ok else 'REFUSED'}")
    sys.exit(not ok)


if __name__ == "__main__":
    main()
