"""FP16 vs INT8 per-layer profile comparison, from results/profile/<engine>/layers_profiled.csv (stdlib only).

Writes results/profile/fp16_vs_int8.csv: rows grouped by layer type and by module group (DINOv2 layers summed),
count and profiled time per engine and the INT8 - FP16 delta. Times are from the PROFILED run (per-layer sync,
overhead grows with the number of layers); the timed-run GPU compute means are added as a separate row.
"""

import collections
import csv
import json
import sys
from pathlib import Path

ROOT = Path("results/profile")
ENG = {"fp16": "rfdetr-nano_b1_op17_fp16_trt10.16", "int8": "rfdetr-nano_b1_op17_int8_trt10.16"}


def group_module(m: str) -> str:
    return "backbone.dinov2 (12 layers)" if m.startswith("backbone.dinov2") else m


def main() -> None:
    if len(sys.argv) > 1:
        ENG["int8"] = sys.argv[1]
    data = {k: list(csv.DictReader(open(ROOT / v / "layers_profiled.csv"))) for k, v in ENG.items()}
    out = []
    for dim, key in (("layer_type", lambda r: r["layer_type"]),
                     ("category", lambda r: r["category"]),
                     ("module_group", lambda r: group_module(r["module"]))):
        agg = {k: collections.defaultdict(lambda: [0, 0.0]) for k in data}
        for k, rows in data.items():
            for r in rows:
                agg[k][key(r)][0] += 1
                agg[k][key(r)][1] += float(r["avg_ms"])
        for g in sorted(set(agg["fp16"]) | set(agg["int8"])):
            f, i = agg["fp16"].get(g, [0, 0.0]), agg["int8"].get(g, [0, 0.0])
            out.append({"dimension": dim, "group": g, "fp16_n": f[0], "fp16_ms": round(f[1], 4),
                        "int8_n": i[0], "int8_ms": round(i[1], 4), "delta_ms": round(i[1] - f[1], 4)})
    s = {k: json.loads((ROOT / v / "summary.json").read_text()) for k, v in ENG.items()}
    for name, field in (("TOTAL profiled run (sum of layers)", "sum_layer_avg_ms_profiled_run"),
                        ("TOTAL timed run (CUDA graph, GPU compute mean)", "gpu_compute_mean_ms_timed_run")):
        out.append({"dimension": "total", "group": name, "fp16_n": len(data["fp16"]),
                    "fp16_ms": round(s["fp16"][field], 4), "int8_n": len(data["int8"]),
                    "int8_ms": round(s["int8"][field], 4), "delta_ms": round(s["int8"][field] - s["fp16"][field], 4)})
    with open(ROOT / "fp16_vs_int8.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f"wrote {ROOT / 'fp16_vs_int8.csv'} ({len(out)} rows)")


if __name__ == "__main__":
    main()
