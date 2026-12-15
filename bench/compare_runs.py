"""Compare control runs with reference runs from results/bench/summary.csv (stdlib only).

Relative delta = (control - reference) / reference on the run-level medians over reps; a metric is flagged when
|delta| > --threshold-pct. Writes the table to --out (CSV) and prints it.
"""

import argparse
import csv
from pathlib import Path

METRICS = ["lat_p50_ms_median", "lat_p99_ms_median", "throughput_img_s_median", "VDD_IN_idle_mW_median",
           "VDD_IN_run_mW_median", "VDD_IN_mJ_per_img_total_median", "VDD_IN_mJ_per_img_incr_median",
           "tj_start_C_median", "tj_end_C_median"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="+", required=True, help="ref_run_id:control_run_id ...")
    ap.add_argument("--summary", default="results/bench/summary.csv")
    ap.add_argument("--threshold-pct", type=float, default=2.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    runs = {r["run_id"]: r for r in csv.DictReader(open(args.summary))}
    out = []
    for pair in args.pairs:
        ref_id, ctl_id = pair.split(":")
        ref, ctl = runs[ref_id], runs[ctl_id]
        for m in METRICS:
            a, b = float(ref[m]), float(ctl[m])
            rel = 100 * (b - a) / a if a else float("nan")
            flag = "" if m.startswith("tj_") else ("EXCEEDS" if abs(rel) > args.threshold_pct else "ok")
            out.append({"kind": ref["kind"], "precision": ref["precision"], "metric": m, "reference": a,
                        "control": b, "delta_pct": round(rel, 2), "threshold_pct": args.threshold_pct,
                        "verdict": flag or "info (temperature)", "reference_run": ref_id, "control_run": ctl_id})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(f"{r['kind']:8s} {r['metric']:32s} ref {r['reference']:>10.3f}  ctl {r['control']:>10.3f}  "
              f"{r['delta_pct']:+7.2f} %  {r['verdict']}")


if __name__ == "__main__":
    main()
