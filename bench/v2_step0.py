"""v2 step 0: verdicts of the two controls, from results files only (stdlib, host). Rules: docs/v2_protocol.md, section 6.

  --gate-witness   exit 1 if today's FP16 + CUDA graph witness is more than 2 % away from its v1 p50
  (default)        write results/v2/step0/{control1_cuda_graph.csv,control2_typing.csv,control2_reformat.csv,verdicts.csv,
                   posthoc.csv,step0.json}
All p50 are medians over the repetitions of a run of the per-repetition p50, as in v1.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import re
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TAG = "rfdetr-nano_b1_op17"
V1_RUNS = {"fp16": ("20261214-142429_25W_jc_fp16_trtexec", "20261214-144111_25W_jc_fp16_e2e"),
           "int8": ("20261214-142958_25W_jc_int8_trtexec", "20261214-144656_25W_jc_int8_e2e")}
LABEL = {"fp16": "FP16", "int8": "INT8 (Q/DQ, rest FP16)", "fp16st": "FP16 (strongly typed)"}
BENCH, OUT = Path("results/v2/bench"), Path("results/v2/step0")
ST_PROFILE = Path(f"results/v2/profile/{TAG}_fp16st_trt10.16")
GATE_PCT, CONFIRM, REFUTE, FASTER_PCT = 2.0, 0.80, 0.20, 2.0
TYPES = ("fusion", "gemm", "kgen", "Reformat")


def reps(run_dir: Path) -> list[dict]:
    run = json.loads((REPO / run_dir / "run.json").read_text())
    return [json.loads((REPO / run_dir / r).read_text())["worker"] for r in run["reps"]]


def med(vals) -> float:
    return statistics.median(vals)


def gpu_p50(run_dir: Path) -> float:
    return med(w["gpu_compute_ms"]["p50"] for w in reps(run_dir))


def layer_counts(profile_dir: Path) -> dict:
    rows = list(csv.DictReader(open(REPO / profile_dir / "layers_profiled.csv")))
    n = collections.Counter(r["layer_type"] for r in rows)
    ms = collections.Counter()
    for r in rows:
        ms[r["layer_type"]] += float(r["avg_ms"])
    return {**{t: n[t] for t in TYPES}, "total": len(rows), "ms": {t: ms[t] for t in TYPES} | {"total": sum(ms.values())}}


def reformat_position(layer: dict) -> str:
    """The ONNX tensor a Reformat works on, whichever side TensorRT put the copy on; the Q/DQ suffix of a tensor
    is dropped. The copies of the network input (cast, Q, layout) form one position."""
    i, o = layer["Inputs"][0]["Name"], layer["Outputs"][0]["Name"]
    t = re.sub(r"_(Quantize|Dequantize)Linear_Output$", "", o if i.startswith("Reformatted") else i)
    return "network input" if t in ("input", "input_cast_to_fp16") or "/embeddings/Cast_output_0" in t else t


def reformats(profile_dir: Path) -> list[dict]:
    """Reformat layers of a profiled engine: position, category (bench/profile_layers.py) and profiled time."""
    d = REPO / profile_dir
    prof = {r["name"]: r for r in csv.DictReader(open(d / "layers_profiled.csv"))}
    ls = [x for x in json.loads((d / "layers.json").read_text())["Layers"] if isinstance(x, dict)]
    return [{"position": reformat_position(x), "category": prof[x["Name"]]["category"],
             "dtypes": f"{prof[x['Name']]['in_dtypes']}->{prof[x['Name']]['out_dtypes']}",
             "ms": float(prof[x["Name"]]["avg_ms"])} for x in ls if x.get("LayerType") == "Reformat"]


def compare_reformats(dirs: dict[str, Path]) -> tuple[list[dict], dict]:
    ref = {p: reformats(d) for p, d in dirs.items()}
    positions = list(dict.fromkeys(r["position"] for p in ("int8", "fp16st", "fp16") for r in ref[p]))
    rows = []
    for pos in positions:
        row = {"position": pos}
        for p in dirs:
            here = [r for r in ref[p] if r["position"] == pos]
            row |= {f"{p}_n": len(here), f"{p}_category": "+".join(r["category"] for r in here),
                    f"{p}_dtypes": "+".join(r["dtypes"] for r in here), f"{p}_ms": round(sum(r["ms"] for r in here), 4)}
        rows.append(row)
    both = [r for r in rows if r["fp16st_n"] and r["int8_n"]]
    tot = {p: sum(r["ms"] for r in ref[p]) for p in dirs}
    return rows, {
        "n": {p: len(ref[p]) for p in dirs},
        "by_category": {p: {c: {"n": sum(r["category"] == c for r in ref[p]),
                                "ms": sum(r["ms"] for r in ref[p] if r["category"] == c)}
                            for c in ("reformat_qdq", "reformat_other")} for p in dirs},
        "ms_total": tot,
        "positions": {p: sum(bool(r[f"{p}_n"]) for r in rows) for p in dirs},
        "positions_in_both_fp16st_and_int8": len(both),
        "of_which_same_category": sum(r["fp16st_category"] == r["int8_category"] for r in both),
        "ms_at_common_positions": {p: sum(r[f"{p}_ms"] for r in both) for p in ("fp16st", "int8")},
        "share_of_int8_extra_reformat_ms_already_in_fp16st_pct":
            100 * (tot["fp16st"] - tot["fp16"]) / (tot["int8"] - tot["fp16"]),
        "note": "same position does not prove same cause; strong typing and explicit casts are not separated"}


def v1_baselines() -> dict:
    out = {}
    for p, (trt, e2e) in V1_RUNS.items():
        ws = reps(Path("results/bench") / e2e)
        out[p] = {"graph_p50_ms": gpu_p50(Path("results/bench") / trt),
                  "infer_p50_ms": med(w["latency_ms"]["infer"]["p50"] for w in ws),
                  "pre_p50_ms": med(w["latency_ms"]["pre"]["p50"] for w in ws),
                  "layers": layer_counts(Path(f"results/profile/{TAG}_{p}_trt10.16")),
                  "source": [f"results/bench/{trt}", f"results/bench/{e2e}", f"results/profile/{TAG}_{p}_trt10.16"]}
    return out


def v2_run(suffix: str) -> Path:
    found = sorted((REPO / BENCH).glob(f"*_{suffix}/run.json"))
    if len(found) != 1:
        raise SystemExit(f"expected one finished run *_{suffix} in {BENCH}, found {len(found)}")
    return found[0].parent.relative_to(REPO)


def witness(b: dict) -> dict:
    d = v2_run("fp16_trtexec_witness")
    p50 = gpu_p50(d)
    delta = 100 * (p50 / b["fp16"]["graph_p50_ms"] - 1)
    return {"run": str(d), "p50_ms": p50, "v1_p50_ms": b["fp16"]["graph_p50_ms"], "delta_pct": delta,
            "threshold_pct": GATE_PCT, "pass": abs(delta) <= GATE_PCT}


def share_verdict(share: float) -> str:
    return "confirmed" if share >= CONFIRM else "refuted" if share <= REFUTE else "partial"


def control1(b: dict, wit: dict) -> list[dict]:
    rows = []
    for p in ("fp16", "int8"):
        d = v2_run(f"{p}_trtexec_nograph")
        ws = reps(d)
        if any(w["cuda_graph"] for w in ws):
            raise SystemExit(f"{d}: a CUDA graph was used")
        p50 = med(w["gpu_compute_ms"]["p50"] for w in ws)
        g, i = b[p]["graph_p50_ms"], b[p]["infer_p50_ms"]
        share = (p50 - g) / (i - g)
        rows.append({"engine": LABEL[p], "graph_p50_ms_v1": round(g, 4), "infer_stage_p50_ms_v1": round(i, 4),
                     "gap_ms": round(i - g, 4), "no_graph_p50_ms": round(p50, 4),
                     "no_graph_p50_ms_min_rep": round(min(w["gpu_compute_ms"]["p50"] for w in ws), 4),
                     "no_graph_p50_ms_max_rep": round(max(w["gpu_compute_ms"]["p50"] for w in ws), 4),
                     "no_graph_p99_ms": round(med(w["gpu_compute_ms"]["p99"] for w in ws), 4),
                     "no_graph_enqueue_p50_ms": round(med(w["enqueue_ms"]["p50"] for w in ws), 4),
                     "explained_share_pct": round(100 * share, 1),
                     "explained_share_pct_vs_witness": round(100 * (p50 - wit["p50_ms"]) / (i - wit["p50_ms"]), 1)
                     if p == "fp16" else "",
                     "unexplained_ms": round(i - p50, 4), "verdict": share_verdict(share), "source": str(d)})
    return rows


def control2(b: dict, wit: dict) -> tuple[list[dict], dict]:
    d = v2_run("fp16st_trtexec")
    rec = json.loads((REPO / f"results/v2/engines/{TAG}_fp16st_trt10.16.json").read_text())
    ver = json.loads((REPO / f"results/v2/engines/{TAG}_fp16st_trt10.16_verify.json").read_text())
    eng = {p: json.loads((REPO / f"results/engines/{TAG}_{p}_trt10.16.json").read_text()) for p in ("fp16", "int8")}
    lay = {"fp16": b["fp16"]["layers"], "fp16st": layer_counts(ST_PROFILE), "int8": b["int8"]["layers"]}
    p50 = {"fp16": b["fp16"]["graph_p50_ms"], "fp16st": gpu_p50(d), "int8": b["int8"]["graph_p50_ms"]}
    dts = {"fp16": eng["fp16"], "fp16st": rec, "int8": eng["int8"]}
    src = {"fp16": b["fp16"]["source"][2], "fp16st": str(ST_PROFILE), "int8": b["int8"]["source"][2]}
    rows = [{"engine": LABEL[p], "p50_ms_cuda_graph": round(p50[p], 4), **{f"n_{t}": lay[p][t] for t in TYPES},
             "n_layers": lay[p]["total"], **{f"ms_{t}": round(lay[p]["ms"][t], 4) for t in TYPES},
             "ms_profiled_total": round(lay[p]["ms"]["total"], 4),
             **{f"n_out_{t}": dts[p]["layers"]["output_dtype_totals"].get(t, 0) for t in ("FP16", "FP32", "INT8")},
             "source": src[p]} for p in ("fp16", "fp16st", "int8")]
    hi, lo, n = (lay[p]["fusion"] for p in ("fp16", "int8", "fp16st"))
    share = (hi - n) / (hi - lo)
    d_v1, d_wit = 100 * (p50["fp16st"] / p50["fp16"] - 1), 100 * (p50["fp16st"] / wit["p50_ms"] - 1)
    return rows, {"n_fusion_fp16st": n, "typing_share_pct": 100 * share, "quantization_share_pct": 100 * (1 - share),
                  "cause": "typing" if share >= CONFIRM else "quantization" if share <= REFUTE else "both",
                  "p50_delta_pct_vs_v1_fp16": d_v1, "p50_delta_pct_vs_witness": d_wit,
                  "more_than_2pct_faster_than_v1_fp16": d_v1 < -FASTER_PCT, "verify": ver["verdict"],
                  "verify_n_dets": [ver["n_ref"], ver["n_trt"]], "verify_min_iou": ver["min_iou"], "run": str(d)}


def posthoc(b: dict, c1: list[dict], c2: list[dict]) -> list[dict]:
    """Readings NOT predicted in the protocol, computed after the results were seen. They have no verdict."""
    ly = {p: list(csv.DictReader(open(REPO / d / "layers_profiled.csv"))) for p, d in
          (("fp16", Path(b["fp16"]["source"][2])), ("fp16st", ST_PROFILE))}
    kgen = {p: sum(float(r["avg_ms"]) for r in ly[p] if r["module"] == "backbone.projector" and r["layer_type"] == "kgen")
            for p in ly}
    t = {r["engine"]: r for r in c2}
    fp, st, q = (t[LABEL[p]] for p in ("fp16", "fp16st", "int8"))
    src2, src1 = str(OUT / "control2_typing.csv"), str(OUT / "control1_cuda_graph.csv")
    rows = []

    def add(quantity: str, value: float, unit: str, how: str, tag: str, source: str) -> None:
        rows.append({"quantity": quantity, "value": round(value, 3), "unit": unit, "how": how, "tag": tag, "source": source})

    k = "p50_ms_cuda_graph"
    add("INT8 vs FP16 (v1 comparison)", q[k] - fp[k], "ms", "INT8 p50 - FP16 p50", "M", src2)
    add("of which FP16 base of the INT8 engine", st[k] - fp[k], "ms", "strongly typed FP16 p50 - FP16 p50", "D", src2)
    add("of which Q/DQ", q[k] - st[k], "ms", "INT8 p50 - strongly typed FP16 p50 (runs of two sessions)", "D", src2)
    add("INT8 vs strongly typed FP16", 100 * (q[k] / st[k] - 1), "%", "same, relative", "D", src2)
    add("profiled extra of strongly typed FP16", st["ms_profiled_total"] - fp["ms_profiled_total"], "ms",
        "sum of layers, profiled runs", "M", src2)
    add("of which Reformat", st["ms_Reformat"] - fp["ms_Reformat"], "ms", "sum of layers, profiled runs", "M", src2)
    add("of which kgen of the projector", kgen["fp16st"] - kgen["fp16"], "ms", "sum of layers, profiled runs", "M",
        f"{b['fp16']['source'][2]}; {ST_PROFILE}")
    e2e = "results/bench/summary.csv"
    v1 = next(r for r in csv.DictReader(open(REPO / e2e)) if r["run_id"] == V1_RUNS["fp16"][1])
    pre = json.loads((REPO / "results/preprocess/variants.json").read_text())["latency_ms"]
    fr = b["fp16"]["pre_p50_ms"] * pre["float_resize"]["p50"] / pre["current"]["p50"]
    gap, g = c1[0]["gap_ms"], b["fp16"]["graph_p50_ms"]
    for name, ms in (("serial", 1000 / float(v1["throughput_img_s_median"]) - gap),
                     ("overlap", b["fp16"]["pre_p50_ms"] + g), ("overlap + float_resize", fr + g)):
        how = "protocol section 5 bound with the inference stage at its CUDA graph p50"
        add(f"{name} + CUDA graph: bound", 1000 / ms, "img/s", how, "D", f"{src1}; {e2e}; results/preprocess/variants.json")
        n = int(1000 / ms / 15)
        add(f"{name} + CUDA graph: largest N below a load of 1", n, "cameras", "floor(bound / 15)", "D", src1)
        add(f"{name} + CUDA graph: load at that N", 100 * n * 15 * ms / 1000, "%", "15 N / bound", "D", src1)
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(REPO / path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gate-witness", action="store_true")
    args = ap.parse_args()
    b = v1_baselines()
    wit = witness(b)
    print(f"witness FP16 + CUDA graph: {wit['p50_ms']:.3f} ms vs v1 {wit['v1_p50_ms']:.3f} ms ({wit['delta_pct']:+.2f} %, "
          f"threshold {GATE_PCT} %): {'PASS' if wit['pass'] else 'FAIL'}")
    if args.gate_witness:
        sys.exit(0 if wit["pass"] else 1)
    c1 = control1(b, wit)
    c2, s2 = control2(b, wit)
    c2r, s2["reformat"] = compare_reformats({"fp16": Path(b["fp16"]["source"][2]), "fp16st": ST_PROFILE,
                                             "int8": Path(b["int8"]["source"][2])})
    verdicts = [{"control": "witness", "hypothesis": "today's setup reproduces v1 (FP16, CUDA graph)",
                 "prediction": f"p50 within {GATE_PCT:.0f} % of {wit['v1_p50_ms']:.2f} ms",
                 "measured": f"{wit['p50_ms']:.2f} ms ({wit['delta_pct']:+.2f} %)",
                 "verdict": "pass" if wit["pass"] else "fail", "tag": "M", "source": wit["run"]}]
    for r in c1:
        verdicts.append({"control": f"1 CUDA graph, {r['engine']}",
                         "hypothesis": "the trtexec vs pipeline inference gap comes from the missing CUDA graph",
                         "prediction": f"{r['infer_stage_p50_ms_v1']:.2f} ms without graph (100 % of a "
                                       f"{r['gap_ms']:.2f} ms gap)",
                         "measured": f"{r['no_graph_p50_ms']:.2f} ms ({r['explained_share_pct']:.0f} % explained)",
                         "verdict": r["verdict"], "tag": "M", "source": str(OUT / "control1_cuda_graph.csv")})
    lay = {r["engine"]: r["n_fusion"] for r in c2}
    verdicts.append({"control": "2 typing mode",
                     "hypothesis": "part of the fusions lost in INT8 comes from strong typing",
                     "prediction": f"fusion layers strictly between {lay[LABEL['int8']]} and {lay[LABEL['fp16']]} "
                                   "(share 20 to 80 %)",
                     "measured": f"{s2['n_fusion_fp16st']} fusion layers (typing {s2['typing_share_pct']:.0f} %, "
                                 f"quantization {s2['quantization_share_pct']:.0f} %); p50 "
                                 f"{s2['p50_delta_pct_vs_v1_fp16']:+.1f} % vs v1 FP16",
                     "verdict": {"both": "confirmed: both causes", "typing": "typing (or explicit casts) is the cause",
                                 "quantization": "refuted: quantization is the cause"}[s2["cause"]],
                     "tag": "M", "source": str(OUT / "control2_typing.csv")})
    (REPO / OUT).mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "control1_cuda_graph.csv", c1)
    write_csv(OUT / "control2_typing.csv", c2)
    write_csv(OUT / "control2_reformat.csv", c2r)
    write_csv(OUT / "verdicts.csv", verdicts)
    write_csv(OUT / "posthoc.csv", posthoc(b, c1, c2))
    (REPO / OUT / "step0.json").write_text(json.dumps(
        {"rules": "docs/v2_protocol.md section 6", "thresholds": {"gate_pct": GATE_PCT, "confirmed_share": CONFIRM,
         "refuted_share": REFUTE}, "v1_baselines": b, "witness": wit, "control1": c1, "control2": s2}, indent=2))
    for v in verdicts:
        print(f"{v['control']}: {v['measured']} -> {v['verdict']}")
    print("reformat: " + json.dumps(s2["reformat"]))


if __name__ == "__main__":
    main()
