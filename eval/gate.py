"""Cross-check a measured COCO AP against Roboflow's published figure; exit 1 if |gap| > --max-gap points.

The reference number is EXTERNAL (published, not measured here); its sources are recorded in the reference JSON.
"""

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--result", required=True)
    ap.add_argument("--reference", default="results/map/reference_roboflow.json")
    ap.add_argument("--max-gap", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    r = json.loads(Path(args.result).read_text())
    ref = json.loads(Path(args.reference).read_text())
    gap = r["AP_pct"] - ref["AP50_95_pct"]
    res = {"result": args.result, "measured_AP_pct": r["AP_pct"], "label": r["label"], "preprocess": r["preprocess"],
           "n_images": r["n_images"], "reference": args.reference, "reference_AP_pct": ref["AP50_95_pct"],
           "gap_pts": round(gap, 2), "max_gap_pts": args.max_gap, "pass": abs(gap) <= args.max_gap}
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(json.dumps(res))
    raise SystemExit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
