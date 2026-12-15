"""INT8 ablation table: reference FP16 / INT8 vs recovery variants (runs in the container; needs onnx).

Reads only result files:
  reference  results/map/rfdetr-nano_{fp16,int8}_trt10.16_{eval,deploy}.json, results/bench/summary.csv (jc trtexec),
             results/profile/<engine stem>/summary.json
  variant v  results/int8_ablation/<v>/{map_eval,map_deploy}.json, *_quantize.json, bench/summary.csv,
             profile/<engine stem>/summary.json
Writes results/int8_ablation/summary.{csv,json}.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

ROOT = Path("results/int8_ablation")


def jload(p: Path) -> dict | None:
    return json.loads(p.read_text()) if p.exists() else None


def bench_row(csv_path: Path, precision_label: str, kind: str = "trtexec", clocks: str = "jc") -> dict | None:
    if not csv_path.exists():
        return None
    rows = [r for r in csv.DictReader(open(csv_path))
            if r["precision"] == precision_label and r["kind"] == kind and r["clocks"] == clocks
            and not r["run_id"].endswith(("_headless", "_rebuilt"))]  # step-5 reference runs, not the control runs
    return rows[-1] if rows else None


def requested_patterns(q: dict) -> tuple[list[str], list[str]]:
    """(requested patterns, names ModelOpt added). Records written before 2026-12-15 hold the list AFTER ModelOpt
    appended its auto-exclusions in place; their requested patterns are read from the EXCL=(...) line of
    scripts/int8_ablation.sh, which produced them."""
    if "nodes_to_exclude_requested" in q:
        req = q["nodes_to_exclude_requested"] or []
        return req, [n for n in (q["nodes_to_exclude_after_modelopt"] or []) if n not in req]
    final = q["nodes_to_exclude"] or []
    if not final:  # nothing requested -> ModelOpt had no list to append to: its auto-exclusions were not recorded
        return [], None
    m = re.search(r"^EXCL=\((.*)\)$", Path("scripts/int8_ablation.sh").read_text(), re.M)
    req = re.findall(r"'([^']*)'", m.group(1))
    return req, [n for n in final if n not in req]


def qdq_stats(onnx_path: str, patterns: list[str] | None) -> dict:
    import onnx

    m = onnx.load(onnx_path, load_external_data=False)
    ops = [n.op_type for n in m.graph.node]
    out = {"n_QuantizeLinear": ops.count("QuantizeLinear"), "n_DequantizeLinear": ops.count("DequantizeLinear")}
    if patterns:
        src = onnx.load("data/models/rfdetr-nano_b1_op17.onnx", load_external_data=False)
        out["n_nodes_excluded"] = sum(any(re.match(p, n.name) for p in patterns) for n in src.graph.node)
    return out


def main() -> None:
    fp16_eval = jload(Path("results/map/rfdetr-nano_fp16_trt10.16_eval.json"))
    fp16_deploy = jload(Path("results/map/rfdetr-nano_fp16_trt10.16_deploy.json"))
    rows = []
    entries = [
        ("ref_fp16", "FP16", Path("results/map/rfdetr-nano_fp16_trt10.16"), Path("results/bench/summary.csv"),
         "FP16", Path("results/profile/rfdetr-nano_b1_op17_fp16_trt10.16/summary.json"), None),
        ("ref_int8", "INT8 (Q/DQ, rest FP16)", Path("results/map/rfdetr-nano_int8_trt10.16"),
         Path("results/bench/summary.csv"), "INT8 (Q/DQ, rest FP16)",
         Path("results/profile/rfdetr-nano_b1_op17_int8_trt10.16/summary.json"),
         Path("results/engines/rfdetr-nano_b1_op17_int8qdq_entropy_hpfp16_quantize.json")),
    ]
    for vdir in sorted(p for p in ROOT.iterdir() if p.is_dir()) if ROOT.exists() else []:
        q = next(iter(sorted(vdir.glob("*_quantize.json"))), None)
        prof = next(iter(sorted(vdir.glob("profile/*/summary.json"))), None)
        m = jload(vdir / "map_eval.json") or jload(vdir / "map_deploy.json") or {}
        entries.append((vdir.name, m.get("label", vdir.name), vdir / "map", vdir / "bench/summary.csv",
                        m.get("label"), prof, q))
    for name, label, map_prefix, bench_csv, bench_label, prof_path, q_path in entries:
        if map_prefix.name == "map":
            me, md = jload(map_prefix.parent / "map_eval.json"), jload(map_prefix.parent / "map_deploy.json")
        else:
            me, md = jload(Path(f"{map_prefix}_eval.json")), jload(Path(f"{map_prefix}_deploy.json"))
        b = bench_row(bench_csv, bench_label) if bench_label else None
        prof = jload(prof_path) if prof_path else None
        q = jload(q_path) if q_path else None
        row = {
            "variant": name, "label": label,
            "calibration": q["calibration_method"] if q else None,
            "nodes_to_exclude_requested": " ".join(requested_patterns(q)[0]) if q else None,
            "n_auto_excluded_by_modelopt": (lambda a: "not recorded" if a is None else len(a))(requested_patterns(q)[1])
            if q else None,
            "AP_eval_pct": me["AP_pct"] if me else None,
            "AP_deploy_pct": md["AP_pct"] if md else None,
            "dAP_eval_vs_fp16_pts": round(me["AP_pct"] - fp16_eval["AP_pct"], 2) if me and fp16_eval else None,
            "dAP_deploy_vs_fp16_pts": round(md["AP_pct"] - fp16_deploy["AP_pct"], 2) if md and fp16_deploy else None,
            "trtexec_gpu_p50_ms": b and float(b["lat_p50_ms_median"]),
            "trtexec_gpu_p99_ms": b and float(b["lat_p99_ms_median"]),
            "trtexec_img_s": b and float(b["throughput_img_s_median"]),
            "trtexec_VDD_IN_mJ_per_img": b and float(b["VDD_IN_mJ_per_img_total_median"]),
            "profile_sum_layers_ms": prof and round(prof["sum_layer_avg_ms_profiled_run"], 4),
            "profile_int8_boundary_n": prof and prof["int8_boundary_layers"]["n"],
            "profile_int8_boundary_ms": prof and round(prof["int8_boundary_layers"]["ms"], 4),
            "profile_reformat_qdq_n": prof and prof["by_category"].get("reformat_qdq", {}).get("n", 0),
        }
        if q:
            row.update(qdq_stats(q["qdq_onnx"], requested_patterns(q)[0]))
        rows.append(row)
    ROOT.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(ROOT / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    (ROOT / "summary.json").write_text(json.dumps(rows, indent=2))
    for r in rows:
        print(json.dumps(r))


if __name__ == "__main__":
    main()
