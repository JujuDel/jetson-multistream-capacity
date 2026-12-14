"""Report where ModelOpt placed Q/DQ in the INT8 ONNX, and which compute ops stay in high precision.

A compute node counts as "int8" when at least one of its non-constant data inputs comes from a DequantizeLinear
(i.e. TensorRT can fuse Q/DQ into an INT8 kernel). For MatMul we split weight-GEMMs (one input is an initializer
or a DQ of an initializer) from activation x activation MatMuls (attention Q.K^T and attn.V).
Output tensor dtype (FP16 / FP32) is read from ONNX shape/type inference.
"""

import argparse
import collections
import json
from pathlib import Path

import onnx
from onnx import TensorProto

WATCH = ["Conv", "MatMul", "Gemm", "LayerNormalization", "Softmax", "GridSample", "Add", "Mul", "Erf", "Sigmoid",
         "TopK", "ReduceMean"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default="data/models/rfdetr-nano_b1_op17_int8qdq_entropy_hpfp16.onnx")
    args = ap.parse_args()

    m = onnx.shape_inference.infer_shapes(onnx.load(args.onnx))
    g = m.graph
    inits = {i.name for i in g.initializer}
    producer = {o: n for n in g.node for o in n.output}
    dtype = {v.name: v.type.tensor_type.elem_type for v in list(g.value_info) + list(g.input) + list(g.output)}

    def is_const(t: str) -> bool:
        if t in inits:
            return True
        p = producer.get(t)
        if p is None:
            return False
        if p.op_type == "Constant":
            return True
        if p.op_type in ("DequantizeLinear", "QuantizeLinear", "Cast", "Transpose", "Reshape", "Identity"):
            return is_const(p.input[0])
        return False

    def fed_by_dq(t: str) -> bool:
        p = producer.get(t)
        return p is not None and p.op_type == "DequantizeLinear"

    stats = collections.defaultdict(collections.Counter)
    unquantized = collections.defaultdict(list)
    for n in g.node:
        if n.op_type not in WATCH:
            continue
        data_in = [t for t in n.input if t and not is_const(t)]
        weight_in = [t for t in n.input if t and is_const(t)]
        kind = n.op_type
        if n.op_type == "MatMul":
            kind = "MatMul(weight)" if weight_in else "MatMul(act x act)"
        q = any(fed_by_dq(t) for t in data_in)
        out_dt = TensorProto.DataType.Name(dtype.get(n.output[0], 0)) if n.output else "?"
        stats[kind]["total"] += 1
        stats[kind]["int8_input" if q else "high_precision_input"] += 1
        stats[kind][f"out_{out_dt}"] += 1
        if not q and kind in ("Conv", "MatMul(weight)", "Gemm", "MatMul(act x act)"):
            unquantized[kind].append(n.name)

    ops = collections.Counter(n.op_type for n in g.node)
    res = {
        "onnx": args.onnx,
        "n_QuantizeLinear": ops["QuantizeLinear"],
        "n_DequantizeLinear": ops["DequantizeLinear"],
        "n_Cast": ops["Cast"],
        "per_op": {k: dict(v) for k, v in sorted(stats.items())},
        "unquantized_compute_nodes": {k: v for k, v in unquantized.items()},
        "definition": "int8_input = at least one non-constant input produced by DequantizeLinear",
    }
    out = Path("results/engines") / f"{Path(args.onnx).stem}_qdq_placement.json"
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "unquantized_compute_nodes"}, indent=2))
    print({k: len(v) for k, v in unquantized.items()})
    for k, v in unquantized.items():
        print(k, v[:12])


if __name__ == "__main__":
    main()
