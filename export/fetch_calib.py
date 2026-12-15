"""Fetch the exact INT8 calibration images listed in results/calib/<tag>.csv and verify their sha256 (stdlib only).

The list (image_id, file_name, sha256) was produced by export/prepare_calib.py (seeded sample of COCO train2017).
This downloads only those images, one by one, from images.cocodataset.org/train2017/ (no full train2017 archive),
skips files already present with the right hash, and fails if any hash differs.
Then `./docker/run.sh python3 export/prepare_calib.py` re-draws the same sample, finds the images in place (no
download) and writes the preprocessed .npy used by quantize_int8.py.
Usage: python3 export/fetch_calib.py [--list results/calib/calib_train2017_n500_seed0_r384.csv] [--limit N]
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import hashlib
import sys
import time
import urllib.request
from pathlib import Path

BASE_URL = "http://images.cocodataset.org/train2017/"


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def fetch(row: dict, dst_dir: Path, retries: int = 5) -> tuple[str, str]:
    """Returns (file_name, status) with status in {present, downloaded, MISMATCH, FAILED: ...}."""
    dst = dst_dir / row["file_name"]
    if dst.exists() and sha256(dst) == row["sha256"]:
        return row["file_name"], "present"
    err = ""
    for attempt in range(retries):
        try:
            tmp = dst.with_suffix(".part")
            with urllib.request.urlopen(BASE_URL + row["file_name"], timeout=60) as r:
                tmp.write_bytes(r.read())
            if sha256(tmp) != row["sha256"]:
                tmp.unlink()
                return row["file_name"], "MISMATCH"
            tmp.rename(dst)
            return row["file_name"], "downloaded"
        except OSError as e:  # network error: retry with backoff
            err = f"{type(e).__name__}: {e}"
            time.sleep(15 * (attempt + 1))  # the COCO bucket answers 503 "SlowDown" under load
    return row["file_name"], f"FAILED: {err}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", default="results/calib/calib_train2017_n500_seed0_r384.csv")
    ap.add_argument("--dst", default="data/coco/train2017_calib")
    ap.add_argument("--limit", type=int, default=None, help="only the first N rows (smoke test)")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.list)))[: args.limit]
    dst = Path(args.dst)
    dst.mkdir(parents=True, exist_ok=True)
    with cf.ThreadPoolExecutor(args.workers) as ex:
        res = list(ex.map(lambda r: fetch(r, dst), rows))
    counts: dict[str, int] = {}
    for _, st in res:
        key = st.split(":")[0]
        counts[key] = counts.get(key, 0) + 1
    bad = [(f, st) for f, st in res if st not in ("present", "downloaded")]
    print(f"{len(rows)} images in {args.list}: {counts}")
    for f, st in bad[:10]:
        print(f"  {f}: {st}", file=sys.stderr)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
