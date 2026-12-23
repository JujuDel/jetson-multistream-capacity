"""How much do the detections move when the engine input moves by 1e-6? (container)

The 16 benchmark images through the v1 pipeline, against the same pipeline with uniform noise added to the engine input, and
against float_resize, whose input differs from v1 by about 1e-6. Same pairing and tolerances as bench/float_resize_check.py.
Written after that check failed: it explains the failure and decides nothing (docs/v2_protocol.md, A18).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.float_resize_check import BOX_TOL_PX, SCORE_TOL, pair  # noqa: E402
from bench.slot_pipeline import SlotPipeline  # noqa: E402
from bench.worker_e2e import Pipeline, load_images  # noqa: E402

DRAWS = [(amp, seed) for amp in (1e-6, 1e-7) for seed in (0, 1)]


def noisy(pipe: Pipeline, img: np.ndarray, amp: float, gen: torch.Generator | None) -> dict:
    """v1 pipeline, one image, uniform noise in [-amp, amp] added to the engine input (gen None: no noise)."""
    h, w, _ = img.shape
    pipe.h_stage_np[: h * w * 3] = img.reshape(-1)
    with torch.cuda.stream(pipe.stream):
        x = pipe.preprocess_gpu(h, w)
        if gen is not None:
            x += (torch.rand(x.shape, generator=gen, device="cuda") * 2 - 1) * amp
    pipe.stream.synchronize()
    return pipe.run_tensor(x, (h, w))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", default="data/engines/rfdetr-nano_b1_op17_fp16_trt10.16.engine")
    ap.add_argument("--images", default="data/coco/val2017_dl/val2017/*.jpg")
    ap.add_argument("--out", type=Path, default=Path("results/v2/float_resize/noise_sensitivity.json"))
    a = ap.parse_args()
    imgs, paths = load_images(a.images, 16, (1080, 1920))
    v1 = Pipeline(a.engine, (1080, 1920), 0.5, 300)
    fr = SlotPipeline(a.engine, imgs, 1, 0.5, 300, "float_resize")
    base = [v1(im)[0] for im in imgs]
    runs = {"v1 again (control, must be identical)": [v1(im)[0] for im in imgs],
            "v1 through the noise code, no noise (control, must be identical)": [noisy(v1, im, 0, None) for im in imgs],
            "float_resize": [fr.one(im) for im in imgs]}
    for amp, seed in DRAWS:
        g = torch.Generator("cuda").manual_seed(seed)
        runs[f"v1 + noise {amp:g}, seed {seed}"] = [noisy(v1, im, amp, g) for im in imgs]
    rows = []
    for name, dets in runs.items():
        r = [pair(b, d) for b, d in zip(base, dets)]
        rows.append({"against_v1": name, "images_within_tolerance": sum(x["ok"] for x in r), "n_v1": sum(x["n_v1"] for x in r),
                     "n_other": sum(x["n_new"] for x in r), "n_paired_same_label": sum(x["n_paired"] for x in r),
                     "max_score_diff": max(x["max_score_diff"] for x in r), "max_box_diff_px": max(x["max_box_diff_px"] for x in r),
                     "per_image": [{"file": Path(p).name, **x} for p, x in zip(paths, r)]})
        print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rows[-1].items() if k != "per_image"}, flush=True)
    if any(r["max_score_diff"] or r["max_box_diff_px"] for r in rows[:2]):
        raise SystemExit("a control is not identical to v1: the comparison means nothing")
    a.out.write_text(json.dumps({"what": __doc__.split("\n")[0], "engine": a.engine, "n_images": 16,
                                 "tolerances": {"score": SCORE_TOL, "box_px": BOX_TOL_PX}, "runs": rows}, indent=1))


if __name__ == "__main__":
    main()
