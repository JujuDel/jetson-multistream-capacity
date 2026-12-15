"""Explicit INT8 PTQ of the FP32 ONNX with NVIDIA ModelOpt (Q/DQ insertion), for a strongly typed TensorRT build.

Why this path: TensorRT 10.16 headers mark IInt8Calibrator "Deprecated in TensorRT 10.1. Superseded by explicit
quantization" and BuilderFlag kFP16/kINT8 "Deprecated in TensorRT 10.12. Superseded by strong typing".

Defaults are ModelOpt 0.49 defaults unless stated (recorded in the JSON next to the model):
  calibration_method=entropy, high_precision_dtype=fp16 (non-quantized ops are converted to FP16 in the graph),
  calibration EP = ORT CPU (the onnxruntime wheel in the image is CPU-only).
"""

import argparse
import hashlib
import importlib.metadata
import json
import shutil
import time
from pathlib import Path

import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default="data/models/rfdetr-nano_b1_op17.onnx")
    ap.add_argument("--calib", default="data/calib/calib_train2017_n500_seed0_r384.npy")
    ap.add_argument("--method", default="entropy", choices=["entropy", "max"])
    ap.add_argument("--high-precision", default="fp16", choices=["fp16", "fp32"])
    ap.add_argument("--exclude-op-types", nargs="*", default=None)
    ap.add_argument("--exclude-nodes", nargs="*", default=None)
    ap.add_argument("--suffix", default="")
    ap.add_argument("--res-dir", default="results/engines", help="where the _quantize.json record goes")
    args = ap.parse_args()

    from modelopt.onnx.quantization import quantize

    src = Path(args.onnx)
    tag = f"{src.stem}_int8qdq_{args.method}_hp{args.high_precision}{args.suffix}"
    out = src.with_name(f"{tag}.onnx")
    # ModelOpt 0.49 rewrites its input file in place (adds value_info; see
    # results/engines/modelopt_inplace_rewrite_diff.txt). Quantize a scratch copy, keep the source pristine.
    src_sha = hashlib.sha256(src.read_bytes()).hexdigest()
    work = src.parent / "_work" / src.name
    work.parent.mkdir(exist_ok=True)
    shutil.copyfile(src, work)
    calib = np.load(args.calib)
    # ModelOpt 0.49 appends its own auto-excluded node names to the list it receives (in place): pass a copy and
    # record the requested patterns and the final list separately.
    excl = list(args.exclude_nodes) if args.exclude_nodes else None
    t0 = time.time()
    quantize(
        onnx_path=str(work),
        quantize_mode="int8",
        calibration_data=calib,
        calibration_method=args.method,
        calibration_eps=["cpu"],
        high_precision_dtype=args.high_precision,
        op_types_to_exclude=args.exclude_op_types,
        nodes_to_exclude=excl,
        output_path=str(out),
        log_file=f"logs/{tag}.modelopt.log",
    )
    dt = time.time() - t0
    assert hashlib.sha256(src.read_bytes()).hexdigest() == src_sha, "source ONNX was modified"
    shutil.rmtree(work.parent, ignore_errors=True)
    rec = {
        "tag": tag,
        "src_onnx": str(src),
        "src_onnx_sha256": src_sha,
        "qdq_onnx": str(out),
        "qdq_onnx_sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "qdq_onnx_bytes": out.stat().st_size,
        "calibration_data": args.calib,
        "calibration_images": int(calib.shape[0]),
        "calibration_method": args.method,
        "calibration_eps": ["cpu"],
        "high_precision_dtype": args.high_precision,
        "op_types_to_exclude": args.exclude_op_types,
        "nodes_to_exclude": args.exclude_nodes,
        "nodes_to_exclude_requested": args.exclude_nodes,
        "nodes_to_exclude_after_modelopt": excl,
        "quantize_seconds": round(dt, 1),
        "modelopt": importlib.metadata.version("nvidia-modelopt"),
        "onnxruntime": importlib.metadata.version("onnxruntime"),
    }
    Path(args.res_dir).mkdir(parents=True, exist_ok=True)
    Path(f"{args.res_dir}/{tag}_quantize.json").write_text(json.dumps(rec, indent=2))
    print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main()
