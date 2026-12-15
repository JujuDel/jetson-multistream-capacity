"""Aggregate results/bench/*/rep*.json into CSV tables (stdlib only). Every table number comes from these files.

  results/bench/summary_reps.csv  one row per repetition
  results/bench/summary.csv       one row per run: median over reps (and min/max of the per-rep p99)
Latency column = e2e 'total' for kind=e2e, trtexec GPU compute time for kind=trtexec.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

def rep_row(run: dict, rep: dict) -> dict:
    w, p, c = rep["worker"], rep["power"], rep["checks"]
    lat = w["latency_ms"]["total"] if run["kind"] == "e2e" else w["gpu_compute_ms"]
    vin, cg, soc = (p["rails"][k] for k in ("VDD_IN", "VDD_CPU_GPU_CV", "VDD_SOC"))
    rs = p["run_stats"]
    return {
        "run_id": run["run_id"], "rep": rep["rep"], "power_mode": run["power_mode"], "clocks": run.get("clocks"),
        "input_hw": ",".join(w.get("inputs", {}).get("shapes_hw", [])) or "n/a (no data transfers)",
        "precision": run["engine_info"]["label"], "kind": run["kind"],
        "n_images": w["n_images"], "window_s": round(w["window_s"], 2),
        "throughput_img_s": round(w["throughput_img_s"], 2),
        "lat_p50_ms": round(lat["p50"], 3), "lat_p90_ms": round(lat["p90"], 3), "lat_p99_ms": round(lat["p99"], 3),
        "lat_mean_ms": round(lat["mean"], 3), "lat_max_ms": round(lat["max"], 3),
        "VDD_IN_idle_mW": round(vin["idle_mean_mW"]), "VDD_IN_run_mW": round(vin["run_mean_mW"]),
        "VDD_IN_mJ_per_img_total": round(vin["mJ_per_image_total"], 2),
        "VDD_IN_mJ_per_img_incr": round(vin["mJ_per_image_incremental"], 2),
        "VDD_CPU_GPU_CV_run_mW": round(cg["run_mean_mW"]),
        "VDD_CPU_GPU_CV_mJ_per_img_total": round(cg["mJ_per_image_total"], 2),
        "VDD_CPU_GPU_CV_mJ_per_img_incr": round(cg["mJ_per_image_incremental"], 2),
        "VDD_SOC_run_mW": round(soc["run_mean_mW"]),
        "gpu_mhz_min": rs["gpu_hz"]["min"] / 1e6, "gpu_mhz_max": rs["gpu_hz"]["max"] / 1e6,
        "gr3d_pct_mean": round(rs["gr3d_pct"]["mean"], 1), "emc_mhz_mean": round(rs["emc_hz"]["mean"] / 1e6),
        "cpu_load_pct_mean": round(rs["cpu_load_mean_pct"]["mean"], 1),
        "tj_start_C": rs["temp_start_C"]["tj_C"], "tj_end_C": rs["temp_end_C"]["tj_C"],
        "tj_max_C": rs["temp_max_C"]["tj_C"],
        "checks_ok": all(v for k, v in c.items() if isinstance(v, bool)),
        "jetson_clocks_inferred_active": rep["host_metadata_start"]["jetson_clocks"].get("inferred_active"),
        **host_activity_cols(rep),
    }


def host_activity_cols(rep: dict) -> dict:
    """Load / VS Code / agent at rep start and end (empty for runs recorded before host activity existed)."""
    out = {}
    for when, meta in (("start", rep["host_metadata_start"]), ("end", rep["host_metadata_end"])):
        a = meta.get("host_activity")
        out[f"loadavg1_{when}"] = a["loadavg"]["1m"] if a else ""
        out[f"cpu_busy_pct_{when}"] = a["cpu_busy_pct_all_cores"] if a else ""
        out[f"vscode_server_{when}"] = a["vscode_server"]["present"] if a else ""
        out[f"agent_{when}"] = a["agent_node_or_claude"]["present"] if a else ""
    return out


AGG = ["throughput_img_s", "lat_p50_ms", "lat_p90_ms", "lat_p99_ms", "VDD_IN_idle_mW", "VDD_IN_run_mW",
       "VDD_IN_mJ_per_img_total", "VDD_IN_mJ_per_img_incr", "VDD_CPU_GPU_CV_mJ_per_img_total",
       "VDD_CPU_GPU_CV_mJ_per_img_incr", "tj_start_C", "tj_end_C"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/bench")
    ap.add_argument("--runs", nargs="*", default=None, help="run ids to include (default: all)")
    args = ap.parse_args()
    root = Path(args.root)
    rep_rows, run_rows = [], []
    for run_json in sorted(root.glob("*/run.json")):
        run = json.loads(run_json.read_text())
        if args.runs and run["run_id"] not in args.runs:
            continue
        rows = [rep_row(run, json.loads((run_json.parent / r).read_text())) for r in run["reps"]]
        rep_rows += rows
        agg = {k: rows[0][k] for k in ("run_id", "power_mode", "clocks", "precision", "kind", "input_hw")}
        agg["n_reps"] = len(rows)
        agg["min_window_s"] = min(r["window_s"] for r in rows)
        agg.update({f"{k}_median": round(statistics.median(r[k] for r in rows), 3) for k in AGG})
        agg["lat_p99_ms_min_rep"] = min(r["lat_p99_ms"] for r in rows)
        agg["lat_p99_ms_max_rep"] = max(r["lat_p99_ms"] for r in rows)
        agg["all_checks_ok"] = all(r["checks_ok"] for r in rows)
        run_rows.append(agg)
    for name, rows in (("summary_reps.csv", rep_rows), ("summary.csv", run_rows)):
        if not rows:
            continue
        with open(root / name, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        print(f"wrote {root / name} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
