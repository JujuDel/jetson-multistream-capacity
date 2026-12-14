"""Build the INT8 calibration set: N images sampled from COCO train2017 (never val2017) with a fixed seed.

- sample: numpy default_rng(seed).choice over the sorted image ids of instances_train2017.json, without replacement
- download: images.cocodataset.org/train2017/<file_name> into data/coco/train2017_calib/
- record: results/calib/<tag>.csv (id, file_name, sha256) — the exact list used
- preprocess exactly like rfdetr predict/export (ToImage -> float[0,1] -> Resize(no antialias) -> ImageNet Normalize)
  and save a float32 [N,3,H,W] .npy for ModelOpt (data/calib/<tag>.npy, git-ignored)
"""

import argparse
import concurrent.futures as cf
import csv
import hashlib
import json
import urllib.request
from pathlib import Path

import numpy as np


def fetch(file_name: str, dst_dir: Path) -> tuple[str, str]:
    dst = dst_dir / file_name
    if not dst.exists():
        tmp = dst.with_suffix(".part")
        with urllib.request.urlopen(f"http://images.cocodataset.org/train2017/{file_name}", timeout=60) as r:
            tmp.write_bytes(r.read())
        tmp.rename(dst)
    return file_name, hashlib.sha256(dst.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", default="data/coco/annotations/instances_train2017.json")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--res", type=int, default=384)
    args = ap.parse_args()

    tag = f"calib_train2017_n{args.n}_seed{args.seed}_r{args.res}"
    images = json.loads(Path(args.ann).read_text())["images"]
    images = sorted(images, key=lambda im: im["id"])
    rng = np.random.default_rng(args.seed)
    pick = rng.choice(len(images), size=args.n, replace=False)
    chosen = [images[i] for i in sorted(pick)]

    img_dir = Path("data/coco/train2017_calib")
    img_dir.mkdir(parents=True, exist_ok=True)
    with cf.ThreadPoolExecutor(8) as ex:
        hashes = dict(ex.map(lambda im: fetch(im["file_name"], img_dir), chosen))

    rdir = Path("results/calib")
    rdir.mkdir(parents=True, exist_ok=True)
    with open(rdir / f"{tag}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "file_name", "sha256"])
        for im in chosen:
            w.writerow([im["id"], im["file_name"], hashes[im["file_name"]]])

    from rfdetr.export.prepare import make_infer_image  # same transform as rfdetr predict()/export

    arr = np.empty((args.n, 3, args.res, args.res), dtype=np.float32)
    for i, im in enumerate(chosen):
        arr[i] = make_infer_image(str(img_dir / im["file_name"]), (args.res, args.res), 1, device="cpu")[0].numpy()
    out = Path("data/calib") / f"{tag}.npy"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, arr)
    meta = {
        "tag": tag, "source": "COCO train2017", "n": args.n, "seed": args.seed,
        "sampling": "np.random.default_rng(seed).choice(len(images sorted by id), n, replace=False)",
        "n_train2017_images": len(images), "list": str(rdir / f"{tag}.csv"),
        "npy": str(out), "npy_shape": list(arr.shape),
        "preprocess": "rfdetr make_infer_image: ToImage, ToDtype(float32, scale), Resize(antialias=False), Normalize",
        "npy_stats": {"mean": float(arr.mean()), "std": float(arr.std()), "min": float(arr.min()), "max": float(arr.max())},
    }
    (rdir / f"{tag}.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
