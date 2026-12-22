"""Build a TensorRT engine with trtexec and record build time, size, warnings and per-layer precisions.

Precisions (TensorRT 10.16):
  fp32  : plain build. TF32 is ON by default in the 10.16 builder (BuilderConfig.get_flag(TF32) == True) -> "FP32 (TF32)".
  fp16  : --fp16 (weakly typed; flag deprecated since 10.12 but still functional; TensorRT picks per-layer precision
          and emits its FP16 accuracy warnings, which we want to record).
  int8  : explicit Q/DQ ONNX from ModelOpt + --stronglyTyped (no precision flags, as NVIDIA recommends).
  fp16st: ONNX with explicit FP16 types (export/convert_fp16.py) + --stronglyTyped. TensorRT follows the graph types:
          an FP32 ONNX would silently give an FP32 engine, so FP32 weights in the ONNX are refused.
Outputs: data/engines/<tag>.engine (git-ignored, never overwritten without --overwrite) and
<res-dir, default results/engines>/<tag>.{build.log,layers.json,json}.
"""

import argparse
import collections
import hashlib
import json
import re
import subprocess
import time
from pathlib import Path

PRECISION_FLAGS = {"fp32": [], "fp16": ["--fp16"], "int8": ["--stronglyTyped"], "fp16st": ["--stronglyTyped"]}


DTYPE_ALIASES = {"FLOAT": "FP32", "FP32": "FP32", "HALF": "FP16", "FP16": "FP16", "INT8": "INT8", "BF16": "BF16",
                 "INT32": "INT32", "INT64": "INT64", "BOOL": "BOOL", "FP8": "FP8"}
ONNX_OPS_OF_INTEREST = ["LayerNormalization", "Softmax", "MatMul", "Gemm", "Conv", "GridSample", "Erf", "TopK"]


def _dtype(fmt: str) -> str:
    m = re.search(r"(FP32|FP16|BF16|Int8|INT8|Int32|INT32|Int64|INT64|Bool|FP8|Float|Half)", fmt or "")
    return DTYPE_ALIASES.get(m.group(1).upper(), m.group(1)) if m else "none"


def summarize_layers(layers_json: Path) -> dict:
    """Per-engine precision summary. TensorRT 10 fuses most of this graph into Myelin layers ("kgen"/"fusion"), so
    per-ONNX-node precision is recovered from each TRT layer's Metadata ("[ONNX Layer: <name>]"). The dtype reported
    is the I/O dtype of the fused TRT layer containing the node (internal accumulation precision is not exposed)."""
    layers = [l for l in json.loads(layers_json.read_text()).get("Layers", []) if isinstance(l, dict)]
    by_type_dtype = collections.Counter()
    onnx_op_dtype = collections.defaultdict(collections.Counter)
    for l in layers:
        outs = l.get("Outputs", [])
        ins = l.get("Inputs", [])
        out_dt = _dtype(outs[0].get("Format/Datatype", "")) if outs else "none"
        in_dts = sorted({_dtype(i.get("Format/Datatype", "")) for i in ins}) or ["none"]
        by_type_dtype[f"{l.get('LayerType', '?')}|{out_dt}"] += 1
        for onnx_name in re.findall(r"\[ONNX Layer: ([^\]]+)\]", str(l.get("Metadata", ""))):
            op = onnx_name.rsplit("/", 1)[-1].split("_")[0]
            if op in ONNX_OPS_OF_INTEREST:
                onnx_op_dtype[op][f"in={'+'.join(in_dts)} out={out_dt}"] += 1
    totals = collections.Counter(k.split("|")[1] for k in by_type_dtype.elements())
    return {
        "n_layers": len(layers),
        "output_dtype_totals": dict(totals),
        "by_layer_type_and_output_dtype": dict(sorted(by_type_dtype.items())),
        "onnx_op_to_trt_layer_io_dtype": {k: dict(v) for k, v in sorted(onnx_op_dtype.items())},
        "note": "dtype = I/O dtype of the (possibly fused) TRT layer containing the ONNX node; 'none' = sync layers",
    }


def refuse_fp32_weights(onnx_path: str) -> None:
    import onnx

    n = sum(i.data_type == onnx.TensorProto.FLOAT for i in onnx.load(onnx_path).graph.initializer)
    if n:
        raise SystemExit(f"{onnx_path}: {n} FP32 initializers, a strongly typed build would not be FP16 "
                         "(convert it with export/convert_fp16.py first)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default=None)
    ap.add_argument("--precision", required=True, choices=PRECISION_FLAGS)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--power-mode", default="unknown", help="nvpmodel mode at build time (queried on the host)")
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--res-dir", default="results/engines", help="where build log / layers / record go")
    ap.add_argument("--overwrite", action="store_true", help="allow replacing an existing engine file")
    ap.add_argument("--resummarize", action="store_true", help="only recompute 'layers' from existing layers.json")
    args = ap.parse_args()

    if args.resummarize:
        rec_path = Path(args.res_dir) / f"{args.tag}.json"
        rec = json.loads(rec_path.read_text())
        rec["layers"] = summarize_layers(Path(args.res_dir) / f"{args.tag}.layers.json")
        rec_path.write_text(json.dumps(rec, indent=2))
        print(json.dumps(rec["layers"]["onnx_op_to_trt_layer_io_dtype"], indent=1))
        return

    eng_dir, res_dir = Path("data/engines"), Path(args.res_dir)
    eng_dir.mkdir(parents=True, exist_ok=True)
    res_dir.mkdir(parents=True, exist_ok=True)
    engine = eng_dir / f"{args.tag}.engine"
    if engine.exists() and not args.overwrite:
        raise SystemExit(f"{engine} exists; refusing to overwrite (use --overwrite)")
    if args.precision == "fp16st":
        refuse_fp32_weights(args.onnx)
    log = res_dir / f"{args.tag}.build.log"
    layers = res_dir / f"{args.tag}.layers.json"
    cmd = [
        "trtexec", f"--onnx={args.onnx}", f"--saveEngine={engine}", "--skipInference",
        "--profilingVerbosity=detailed", f"--exportLayerInfo={layers}",
        *PRECISION_FLAGS[args.precision], *args.extra,
    ]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True)
    wall = time.time() - t0
    text = p.stdout + p.stderr
    log.write_text(text)
    if p.returncode != 0:
        raise SystemExit(f"trtexec failed ({p.returncode}), see {log}")

    m = re.search(r"Engine built in ([\d.]+) sec", text)
    trt_ver = re.search(r"\[TensorRT v(\d+)\]", text)
    warn_lines = [re.sub(r"^\[\d+/\d+/\d+-\d+:\d+:\d+\] ", "", l) for l in text.splitlines() if "[W]" in l]
    warnings = collections.Counter(re.sub(r"\d+", "N", w)[:300] for w in warn_lines)
    rec = {
        "tag": args.tag,
        "precision": args.precision,
        "onnx": args.onnx,
        "engine": str(engine),
        "engine_bytes": engine.stat().st_size,
        "engine_sha256": hashlib.sha256(engine.read_bytes()).hexdigest(),
        "trtexec_cmd": " ".join(cmd),
        "trtexec_version": trt_ver.group(1) if trt_ver else None,
        "build_seconds_trtexec": float(m.group(1)) if m else None,
        "build_seconds_wall": round(wall, 1),
        "power_mode_at_build": args.power_mode,
        "n_warning_lines": len(warn_lines),
        "warnings_dedup_digits_as_N": dict(warnings.most_common()),
        "layers": summarize_layers(layers),
        "build_log": str(log),
    }
    (res_dir / f"{args.tag}.json").write_text(json.dumps(rec, indent=2))
    print(json.dumps({k: v for k, v in rec.items() if k != "layers"}, indent=2))
    print(json.dumps(rec["layers"]["output_dtype_totals"]))


if __name__ == "__main__":
    main()
