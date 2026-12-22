"""FP32 ONNX -> ONNX with explicit FP16 types, for a strongly typed FP16 TensorRT build (v2 step 0, control 2).

Why explicit types: with --stronglyTyped TensorRT follows the types of the graph, so the FP32 source ONNX would give
an FP32 engine.
Why this path: the converter must be the one that produced the FP16 part of the INT8 (Q/DQ, rest FP16) model, otherwise
the comparison mixes the typing mode with a second converter. The same entry point is therefore called
(modelopt.onnx.quantization.quantize, high_precision_dtype=fp16, as in export/quantize_int8.py) with every node
excluded from quantization: no Q/DQ is inserted, and ModelOpt still runs its opset upgrade and convert_to_f16.
This is checked, not assumed: with --compare-qdq the Q/DQ pairs are removed from the INT8 model and the remaining
graph is compared with this one (nodes, attributes, connections, initializers).
"""

import argparse
import collections
import hashlib
import importlib.metadata
import json
import shutil
import time
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

DT = onnx.TensorProto.DataType.Name


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def graph_types(m: onnx.ModelProto) -> dict:
    return {
        "opset": {o.domain or "ai.onnx": o.version for o in m.opset_import},
        "ir_version": m.ir_version,
        "n_nodes": len(m.graph.node),
        "initializer_dtypes": dict(collections.Counter(DT(i.data_type) for i in m.graph.initializer)),
        "cast_targets": dict(collections.Counter(DT(a.i) for n in m.graph.node if n.op_type == "Cast"
                                                 for a in n.attribute if a.name == "to")),
        "io_dtypes": {v.name: DT(v.type.tensor_type.elem_type) for v in [*m.graph.input, *m.graph.output]},
    }


def strip_qdq(m: onnx.ModelProto) -> tuple[list[onnx.NodeProto], dict[str, str], int]:
    """Nodes without Q/DQ, and the tensor renaming (DQ output -> input of its Q) that reconnects the graph."""
    by_out = {o: n for n in m.graph.node for o in n.output}
    alias, n_pairs = {}, 0
    for n in m.graph.node:
        if n.op_type == "DequantizeLinear":
            q = by_out.get(n.input[0])
            if q is None or q.op_type != "QuantizeLinear":
                raise SystemExit(f"DQ without Q upstream: {n.name}")
            alias[n.output[0]] = q.input[0]
            n_pairs += 1
    return [n for n in m.graph.node if n.op_type not in ("QuantizeLinear", "DequantizeLinear")], alias, n_pairs


def compare_with_qdq(fp16: onnx.ModelProto, qdq: onnx.ModelProto) -> dict:
    """Is `fp16` the Q/DQ model minus its Q/DQ pairs? Tensors are compared by producer (node name, output index) or
    initializer content, so tensor renaming does not matter."""
    nodes_q, alias, n_pairs = strip_qdq(qdq)

    def table(nodes, model, alias):
        init = {i.name: i for i in model.graph.initializer}
        prod = {o: (n.name, k) for n in model.graph.node for k, o in enumerate(n.output)}

        def ref(t: str):
            while t in alias:
                t = alias[t]
            if t in init:
                a = numpy_helper.to_array(init[t])
                return ("init", str(a.dtype), a.shape, hashlib.sha256(a.tobytes()).hexdigest())
            return ("node", *prod[t]) if t in prod else ("graph", t)

        return {n.name: (n.op_type, sorted(a.SerializeToString() for a in n.attribute), [ref(i) for i in n.input])
                for n in nodes}

    a, b = table(fp16.graph.node, fp16, {}), table(nodes_q, qdq, alias)
    differ = [k for k in a.keys() & b.keys() if a[k] != b[k]]
    return {
        "definition": "INT8 Q/DQ model with every Q->DQ pair removed vs this FP16 model: node names, op types, "
                      "attributes, input producers, initializer dtype/shape/sha256",
        "n_qdq_pairs_removed": n_pairs,
        "n_nodes_fp16": len(a),
        "n_nodes_int8_without_qdq": len(b),
        "nodes_only_in_fp16": sorted(a.keys() - b.keys())[:20],
        "nodes_only_in_int8": sorted(b.keys() - a.keys())[:20],
        "n_common_nodes_that_differ": len(differ),
        "common_nodes_that_differ": [{"node": k, "op": a[k][0]} for k in sorted(differ)[:20]],
        "identical": a == b,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", default="data/models/rfdetr-nano_b1_op17.onnx")
    ap.add_argument("--calib", default="data/calib/calib_train2017_n500_seed0_r384.npy",
                    help="only its first image is used (ModelOpt runs one inference to detect GEMV patterns)")
    ap.add_argument("--compare-qdq", default="data/models/rfdetr-nano_b1_op17_int8qdq_entropy_hpfp16.onnx")
    ap.add_argument("--suffix", default="_fp16explicit")
    ap.add_argument("--res-dir", default="results/v2/engines")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    from modelopt.onnx.quantization import quantize

    src = Path(args.onnx)
    out = src.with_name(f"{src.stem}{args.suffix}.onnx")
    if out.exists() and not args.overwrite:
        raise SystemExit(f"{out} exists; refusing to overwrite (use --overwrite)")
    src_sha = sha256(src)
    # ModelOpt rewrites its input file in place (export/quantize_int8.py): work on a scratch copy.
    work = src.parent / "_work" / src.name
    work.parent.mkdir(exist_ok=True)
    shutil.copyfile(src, work)
    calib = np.array(np.load(args.calib, mmap_mode="r")[:1])
    t0 = time.time()
    quantize(onnx_path=str(work), quantize_mode="int8", calibration_data=calib, calibration_method="entropy",
             calibration_eps=["cpu"], high_precision_dtype="fp16", nodes_to_exclude=[".*"], output_path=str(out),
             log_file=f"logs/{out.stem}.modelopt.log")
    dt = time.time() - t0
    shutil.rmtree(work.parent, ignore_errors=True)
    if sha256(src) != src_sha:
        raise SystemExit("source ONNX was modified")

    m = onnx.load(out)
    n_qdq = sum(n.op_type in ("QuantizeLinear", "DequantizeLinear") for n in m.graph.node)
    if n_qdq:
        raise SystemExit(f"{n_qdq} Q/DQ nodes in {out}: exclusion did not work")
    rec = {
        "tag": out.stem,
        "src_onnx": str(src),
        "src_onnx_sha256": src_sha,
        "fp16_onnx": str(out),
        "fp16_onnx_sha256": sha256(out),
        "fp16_onnx_bytes": out.stat().st_size,
        "converter": "modelopt.onnx.quantization.quantize(quantize_mode=int8, high_precision_dtype=fp16, "
                     "nodes_to_exclude=['.*']) -> convert_to_f16, no Q/DQ inserted",
        "convert_seconds": round(dt, 1),
        "types_source": graph_types(onnx.load(src)),
        "types_fp16": graph_types(m),
        "vs_int8_qdq_model": {"model": args.compare_qdq, "sha256": sha256(Path(args.compare_qdq)),
                              **compare_with_qdq(m, onnx.load(args.compare_qdq))},
        "modelopt": importlib.metadata.version("nvidia-modelopt"),
        "onnx": onnx.__version__,
        "onnxruntime": importlib.metadata.version("onnxruntime"),
    }
    Path(args.res_dir).mkdir(parents=True, exist_ok=True)
    (Path(args.res_dir) / f"{out.stem}_convert.json").write_text(json.dumps(rec, indent=2))
    print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main()
