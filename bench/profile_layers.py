"""Per-layer GPU profile of TensorRT engines and FP16-vs-INT8 style comparison (runs in the container).

trtexec --separateProfileRun: the timed run (CUDA graph, no data transfers) is unaffected by the profiler; a second
run attaches the per-layer profiler (no CUDA graph, one sync per layer), so per-layer times carry profiler overhead
and their sum exceeds the graph-launched GPU compute time. Both totals are recorded; compare layers WITHIN a profile.

Layer categories (from --exportLayerInfo, profilingVerbosity=detailed, which the engines were built with):
  reformat_qdq    LayerType Reformat with Origin == "QDQ": a Q or DQ that TensorRT could not fuse into a neighbour
  reformat_other  any other Reformat (layout / dtype copies, input cast)
  myelin          LayerType kgen / fusion / gemm: layers emitted by Myelin inside ForeignNode blocks
                  (kgen tactics are named __myl_*; gemm/fusion are xmma GEMMs selected by Myelin)
  conv            CaskConvolution / CaskGemmConvolution (TensorRT-native convolutions)
  sync            signal / wait (multi-stream sync markers), NoOp
  other           anything else
A layer is a "dtype boundary" when the set of its input dtypes differs from its output dtypes (e.g. Int8 -> Half),
whether it is a Reformat or a GEMM with a converting epilogue.
"""

from __future__ import annotations

import argparse
import collections
import csv
import gzip
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.sysinfo import container_metadata  # noqa: E402

DT = {"Float": "FP32", "FP32": "FP32", "Half": "FP16", "FP16": "FP16", "Int8": "INT8", "Int32": "INT32",
      "Int64": "INT64", "Bool": "BOOL"}
DT_RE = re.compile(r"\b(Float|FP32|Half|FP16|Int8|Int32|Int64|Bool)\b")


def dtype(fmt: str) -> str:
    """'Half' or 'Thirty-two wide channel vectorized row major Int8 format' -> FP16 / INT8 (layout ignored)."""
    m = DT_RE.search(fmt or "")
    return DT[m.group(1)] if m else "?"


def category(l: dict) -> str:
    t = l.get("LayerType", "")
    if t == "Reformat":
        return "reformat_qdq" if l.get("Origin") == "QDQ" else "reformat_other"
    if t in ("kgen", "fusion", "gemm"):
        return "myelin"
    if t.startswith("Cask"):
        return "conv"
    if t in ("signal", "wait", "NoOp"):
        return "sync"
    return "other"


LAYER_RE = re.compile(r"layer\.(\d+)")


def module_of(onnx_name: str) -> str:
    """Coarse model module of an ONNX node path (heuristic on rfdetr 1.13.2 export names)."""
    n = onnx_name.strip("/")
    if n.startswith("backbone"):
        if "/projector" in n:
            return "backbone.projector"
        if "embeddings" in n:
            return "backbone.embeddings"
        m = LAYER_RE.search(n)
        return f"backbone.dinov2.layer{int(m.group(1)):02d}" if m else "backbone.other"
    if n.startswith("transformer/decoder/layers."):
        return "decoder.layer" + n.split("/")[2].split(".")[1]
    if n.startswith("transformer/decoder"):
        return "decoder.other"
    if n.startswith("transformer/enc_out") or n.startswith("transformer/enc_output"):
        return "two_stage.enc_out+query_selection"
    if n.startswith("transformer"):
        return "transformer.other"
    if n.startswith(("class_embed", "bbox_embed")):
        return "heads"
    if n.startswith("onnx::") or "_QuantizeLinear" in n or "_DequantizeLinear" in n:
        return "weights_qdq"
    return "other"


def layer_module(l: dict) -> str:
    names = re.findall(r"\[ONNX Layer: ([^\]]+)\]", str(l.get("Metadata", "")))
    if not names:
        return "unattributed (no ONNX metadata)"
    mods = collections.Counter(module_of(n) for n in names)
    return mods.most_common(1)[0][0]


def profile_engine(engine: str, out_dir: Path, warmup_ms: int, duration_s: int) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    prof, layers = out_dir / "profile.json", out_dir / "layers.json"
    cmd = ["trtexec", f"--loadEngine={engine}", "--noDataTransfers", "--useCudaGraph", "--separateProfileRun",
           "--dumpProfile", "--dumpLayerInfo", "--profilingVerbosity=detailed", f"--exportProfile={prof}",
           f"--exportLayerInfo={layers}", f"--warmUp={warmup_ms}", f"--duration={duration_s}", "--iterations=1000",
           "--avgRuns=1"]
    p = subprocess.run(cmd, capture_output=True, text=True)
    with gzip.open(out_dir / "trtexec.log.gz", "wt") as f:
        f.write(p.stdout + p.stderr)
    if p.returncode != 0:
        raise SystemExit(f"trtexec failed for {engine}")
    m = re.search(r"GPU Compute Time: min = [\d.]+ ms, max = [\d.]+ ms, mean = ([\d.]+) ms, median = ([\d.]+) ms",
                  p.stdout)
    prof_rows = [r for r in json.loads(prof.read_text()) if "name" in r]
    linfo = {l["Name"]: l for l in json.loads(layers.read_text())["Layers"] if isinstance(l, dict)}
    rows = []
    for r in prof_rows:
        l = linfo.get(r["name"], {})
        ins = sorted({dtype(i.get("Format/Datatype", "")) for i in l.get("Inputs", [])})
        outs = sorted({dtype(o.get("Format/Datatype", "")) for o in l.get("Outputs", [])})
        rows.append({"name": r["name"], "layer_type": l.get("LayerType", "?"), "category": category(l),
                     "origin": l.get("Origin"), "in_dtypes": "+".join(ins), "out_dtypes": "+".join(outs),
                     "dtype_boundary": bool(ins and outs and set(ins) != set(outs)),
                     "int8_boundary": bool(ins and outs and (("INT8" in ins) != ("INT8" in outs))),
                     "module": layer_module(l),
                     "avg_ms": r["averageMs"], "median_ms": r["medianMs"], "pct": r["percentage"],
                     "tactic": l.get("TacticName", "")[:120]})
    with open(out_dir / "layers_profiled.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    total = sum(r["avg_ms"] for r in rows)
    by_cat = collections.defaultdict(lambda: {"n": 0, "ms": 0.0})
    for r in rows:
        by_cat[r["category"]]["n"] += 1
        by_cat[r["category"]]["ms"] += r["avg_ms"]
    bnd = [r for r in rows if r["dtype_boundary"]]
    bnd_by = collections.Counter(f"{r['in_dtypes']}->{r['out_dtypes']}" for r in bnd)
    i8b = [r for r in rows if r["int8_boundary"]]
    by_mod = collections.defaultdict(lambda: {"n": 0, "ms": 0.0})
    for r in rows:
        by_mod[r["module"]]["n"] += 1
        by_mod[r["module"]]["ms"] += r["avg_ms"]
    summary = {
        "engine": engine,
        "cmd": " ".join(cmd),
        "gpu_compute_mean_ms_timed_run": float(m.group(1)) if m else None,
        "gpu_compute_median_ms_timed_run": float(m.group(2)) if m else None,
        "sum_layer_avg_ms_profiled_run": total,
        "n_layers_profiled": len(rows),
        "by_category": {k: {"n": v["n"], "ms": v["ms"], "pct_of_profiled": 100 * v["ms"] / total}
                        for k, v in sorted(by_cat.items())},
        "dtype_boundary_layers": {"n": len(bnd), "ms": sum(r["avg_ms"] for r in bnd),
                                  "pct_of_profiled": 100 * sum(r["avg_ms"] for r in bnd) / total,
                                  "by_conversion": dict(bnd_by.most_common())},
        "dtype_boundary_reformats_only": {
            "n": sum(r["layer_type"] == "Reformat" for r in bnd),
            "ms": sum(r["avg_ms"] for r in bnd if r["layer_type"] == "Reformat")},
        "int8_boundary_layers": {
            "definition": "INT8 on exactly one side (input vs output dtypes)",
            "n": len(i8b), "ms": sum(r["avg_ms"] for r in i8b),
            "n_reformat": sum(r["layer_type"] == "Reformat" for r in i8b),
            "ms_reformat": sum(r["avg_ms"] for r in i8b if r["layer_type"] == "Reformat")},
        "by_module": {k: v for k, v in sorted(by_mod.items())},
        "top10": sorted(rows, key=lambda r: -r["avg_ms"])[:10],
        "container": container_metadata(),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engines", nargs="+", required=True)
    ap.add_argument("--out-root", default="results/profile")
    ap.add_argument("--warmup-ms", type=int, default=5000)
    ap.add_argument("--duration-s", type=int, default=20)
    args = ap.parse_args()
    root = Path(args.out_root)
    rows, summaries = [], {}
    for e in args.engines:
        s = profile_engine(e, root / Path(e).stem, args.warmup_ms, args.duration_s)
        summaries[Path(e).stem] = s
        row = {"engine": Path(e).stem, "gpu_compute_mean_ms": s["gpu_compute_mean_ms_timed_run"],
               "sum_layers_profiled_ms": round(s["sum_layer_avg_ms_profiled_run"], 4),
               "n_layers": s["n_layers_profiled"]}
        for c in ("reformat_qdq", "reformat_other", "myelin", "conv", "sync", "other"):
            v = s["by_category"].get(c, {"n": 0, "ms": 0.0})
            row[f"{c}_n"], row[f"{c}_ms"] = v["n"], round(v["ms"], 4)
        row["int8_boundary_n"] = s["int8_boundary_layers"]["n"]
        row["int8_boundary_ms"] = round(s["int8_boundary_layers"]["ms"], 4)
        row["int8_boundary_reformat_n"] = s["int8_boundary_layers"]["n_reformat"]
        row["int8_boundary_reformat_ms"] = round(s["int8_boundary_layers"]["ms_reformat"], 4)
        row["dtype_boundary_n"] = s["dtype_boundary_layers"]["n"]
        row["dtype_boundary_ms"] = round(s["dtype_boundary_layers"]["ms"], 4)
        rows.append(row)
        print(json.dumps(row), flush=True)
    with open(root / "compare.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    mods = sorted({m for s in summaries.values() for m in s["by_module"]})
    with open(root / "modules.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["module"] + [f"{k}_{x}" for k in summaries for x in ("n", "ms")])
        for m in mods:
            w.writerow([m] + [v for s in summaries.values()
                              for v in (s["by_module"].get(m, {}).get("n", 0),
                                        round(s["by_module"].get(m, {}).get("ms", 0.0), 4))])
    with open(root / "top10.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["engine", "rank", "avg_ms", "pct", "layer_type", "category", "module", "in_dtypes", "out_dtypes",
                    "name"])
        for k, s in summaries.items():
            for i, r in enumerate(s["top10"], 1):
                w.writerow([k, i, round(r["avg_ms"], 4), round(r["pct"], 2), r["layer_type"], r["category"],
                            r["module"], r["in_dtypes"], r["out_dtypes"], r["name"][:140]])


if __name__ == "__main__":
    main()
