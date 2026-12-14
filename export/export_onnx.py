"""Export RF-DETR to ONNX through rfdetr's public API and validate it with onnx.checker.

Writes the model to data/models/ and a JSON record (versions, hashes, IO, op histogram) to results/export/.
Batch is static (default 1). --batch N gives a static batch-N graph; --dynamic-batch marks the batch axis dynamic
(for later multi-stream work: TensorRT then needs min/opt/max profiles).
"""

import argparse
import collections
import hashlib
import importlib.metadata
import json
import shutil
import time
from pathlib import Path

import onnx
import torch

VARIANTS = {"nano": "RFDETRNano", "small": "RFDETRSmall", "medium": "RFDETRMedium"}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def io_desc(vis) -> list:
    return [
        {
            "name": v.name,
            "dtype": onnx.TensorProto.DataType.Name(v.type.tensor_type.elem_type),
            "shape": [d.dim_value or d.dim_param for d in v.type.tensor_type.shape.dim],
        }
        for v in vis
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="nano", choices=VARIANTS)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--dynamic-batch", action="store_true")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--image", default="data/samples/000000039769.jpg", help="real image used as trace input")
    ap.add_argument("--models-dir", default="data/models")
    ap.add_argument("--results-dir", default="results/export")
    args = ap.parse_args()

    import rfdetr

    model = getattr(rfdetr, VARIANTS[args.variant])()
    tag = f"rfdetr-{args.variant}_{'bdyn' if args.dynamic_batch else f'b{args.batch}'}_op{args.opset}"
    tmp_dir = Path(args.models_dir) / f"_export_{tag}"
    t0 = time.time()
    raw = Path(
        model.export(
            output_dir=str(tmp_dir),
            infer_dir=args.image,
            batch_size=args.batch,
            dynamic_batch=args.dynamic_batch,
            opset_version=args.opset,
            verbose=False,
        )
    )
    export_s = time.time() - t0
    out = Path(args.models_dir) / f"{tag}.onnx"
    shutil.move(str(raw), out)
    shutil.rmtree(tmp_dir, ignore_errors=True)

    # Structural + type/shape-inference check on the file (full_check runs strict shape inference).
    onnx.checker.check_model(str(out), full_check=True)
    m = onnx.load(str(out))
    ops = collections.Counter(n.op_type for n in m.graph.node)
    res = {
        "tag": tag,
        "onnx_path": str(out),
        "onnx_sha256": sha256(out),
        "onnx_bytes": out.stat().st_size,
        "variant": args.variant,
        "resolution": int(model.model_config.resolution),
        "batch": "dynamic" if args.dynamic_batch else args.batch,
        "opset": args.opset,
        "ir_version": m.ir_version,
        "producer": f"{m.producer_name} {m.producer_version}",
        "checker": "onnx.checker.check_model(full_check=True): OK",
        "inputs": io_desc(m.graph.input),
        "outputs": io_desc(m.graph.output),
        "n_nodes": len(m.graph.node),
        "op_histogram": dict(ops.most_common()),
        "export_seconds": round(export_s, 1),
        "versions": {
            "rfdetr": importlib.metadata.version("rfdetr"),
            "torch": torch.__version__,
            "onnx": onnx.__version__,
        },
    }
    rdir = Path(args.results_dir)
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / f"{tag}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "op_histogram"}, indent=2))


if __name__ == "__main__":
    main()
