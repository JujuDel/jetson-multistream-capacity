"""Reference detections of the 16 benchmark frames, one image in flight (container).

Writes one digest per image, no timing. Every frame of a v2 run is compared with it (bench/worker_nstream.py). The first
image is also checked against the detections stored in the v1 end-to-end record.
  --pre v1            the UNCHANGED v1 pipeline (bench/worker_e2e.py)
  --pre float_resize  bench/slot_pipeline.py; refused unless bench/float_resize_check.py accepted it (protocol, A18)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.slot_pipeline import SlotPipeline  # noqa: E402
from bench.worker_e2e import Pipeline, load_images  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--v1-rep", required=True, help="results/bench/<e2e run>/rep0.json of the same engine")
    ap.add_argument("--images", default="data/coco/val2017_dl/val2017/*.jpg")
    ap.add_argument("--pre", choices=["v1", "float_resize"], default="v1")
    ap.add_argument("--acceptance", default="results/v2/float_resize/acceptance_ap.json", help="read with --pre float_resize")
    ap.add_argument("--passes", type=int, default=5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    v1 = json.loads(Path(a.v1_rep).read_text())["worker"]
    imgs, paths = load_images(a.images, 16, (1080, 1920))
    if a.pre == "v1":
        pipe = Pipeline(a.engine, (1080, 1920), v1["threshold"], v1["num_select"])
        one, name = (lambda im: pipe(im)[0]), "bench/worker_e2e.py (v1, unchanged)"
    else:
        if not json.loads(Path(a.acceptance).read_text())["accepted"]:
            raise SystemExit(f"{a.pre} was not accepted ({a.acceptance}): no reference")
        pipe = SlotPipeline(a.engine, imgs, 1, v1["threshold"], v1["num_select"], a.pre)
        one, name = pipe.one, f"bench/slot_pipeline.py, pre={a.pre}, one image in flight"
    digests = [[SlotPipeline.digest(one(im)) for im in imgs] for _ in range(a.passes)]
    if any(d != digests[0] for d in digests):
        raise SystemExit("the pipeline is not deterministic on these images: digests cannot be used")
    d0 = one(imgs[0])
    got = {"n_dets": len(d0["scores"]), "labels": [int(v) for v in d0["labels"]],
           "scores": [round(float(v), 4) for v in d0["scores"]]}
    if a.pre == "v1" and got != v1["sample_output_first_image"]:
        raise SystemExit(f"first image differs from the v1 record:\n{got}\n{v1['sample_output_first_image']}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({
        "engine": a.engine, "engine_sha256": hashlib.sha256(Path(a.engine).read_bytes()).hexdigest(),
        "pipeline": name, "pre": a.pre, "input_hw": "1080x1920", "threshold": v1["threshold"],
        "num_select": v1["num_select"], "identical_passes": a.passes,
        "first_image_equals_v1_record": a.v1_rep if a.pre == "v1" else None,
        "images": [{"file": Path(p).name, "n_dets": n, "crc32": c} for p, (n, c) in zip(paths, digests[0])]}, indent=1))
    print(f"wrote {a.out}: {len(imgs)} images, {a.passes} identical passes" + (", first image equal to the v1 record" if a.pre == "v1" else ""))


if __name__ == "__main__":
    main()
