"""Diagnose raw-output differences between FP32 implementations of the same RF-DETR graph.

Compares, on the same preprocessed input, after 1:1 query matching (see verify_onnx.py):
  torch_cpu  vs ort_cpu (graph opts: all)        <- what verify_onnx.py reports
  torch_cpu  vs ort_cpu (graph opts: disabled)   <- are ORT fusions responsible?
  torch_cpu  vs torch_cuda (FP32, TF32 off)      <- natural FP32 spread of this model across backends
"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from scipy.optimize import linear_sum_assignment


def matched(a, b):
    fa = np.concatenate(a, axis=1).astype(np.float64)
    fb = np.concatenate(b, axis=1).astype(np.float64)
    same = np.abs(fa - fb).max(axis=1)
    cost = np.abs(fa[:, None, :] - fb[None, :, :]).max(axis=2)
    r, c = linear_sum_assignment(cost)
    logit_err = np.abs(a[1] - b[1][c])
    box_err = np.abs(a[0] - b[0][c])
    return {
        "queries_gt_1e-3_same_index": int((same > 1e-3).sum()),
        "permuted": int((r != c).sum()),
        "matched_max_abs_err_boxes": float(box_err.max()),
        "matched_mean_abs_err_boxes": float(box_err.mean()),
        "matched_max_abs_err_logits": float(logit_err.max()),
        "matched_mean_abs_err_logits": float(logit_err.mean()),
        "matched_p99_abs_err_logits": float(np.quantile(logit_err, 0.99)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--image", default="data/samples/000000039769.jpg")
    args = ap.parse_args()

    from rfdetr import RFDETRNano
    from rfdetr.export._backend import _switch_to_export_mode
    from rfdetr.export.prepare import make_infer_image, prepare_export_graph

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    m = RFDETRNano()
    x = make_infer_image(args.image, (384, 384), 1, device="cpu")
    g = prepare_export_graph(copy.deepcopy(m.model.model), m.model_config, shape=(384, 384), device="cpu",
                             infer_dir=args.image)
    _switch_to_export_mode(g.model)
    with torch.no_grad():
        t_cpu = [t.numpy()[0] for t in g.model(x)]
        gm = g.model.cuda()
        t_gpu = [t.cpu().numpy()[0] for t in gm(x.cuda())]

    def run_ort(level):
        so = ort.SessionOptions()
        so.graph_optimization_level = level
        s = ort.InferenceSession(args.onnx, so, providers=["CPUExecutionProvider"])
        return [t[0] for t in s.run(None, {s.get_inputs()[0].name: x.numpy()})]

    res = {
        "torch_cpu_vs_ort_cpu_opt_all": matched(t_cpu, run_ort(ort.GraphOptimizationLevel.ORT_ENABLE_ALL)),
        "torch_cpu_vs_ort_cpu_opt_disabled": matched(t_cpu, run_ort(ort.GraphOptimizationLevel.ORT_DISABLE_ALL)),
        "torch_cpu_vs_torch_cuda_fp32_notf32": matched(t_cpu, t_gpu),
    }
    # Bisect: backbone-only graph (DINOv2 encoder + projector), exported by rfdetr itself.
    bb_dir = Path("data/models/_diag_backbone")
    bb_onnx = RFDETRNano().export(output_dir=str(bb_dir), infer_dir=args.image, backbone_only=True, verbose=False)
    gb = prepare_export_graph(copy.deepcopy(m.model.model), m.model_config, shape=(384, 384), device="cpu",
                              infer_dir=args.image, backbone_only=True)
    _switch_to_export_mode(gb.model)
    with torch.no_grad():
        tb = gb.model(x)
    tb = [t.numpy() for t in (tb if isinstance(tb, (tuple, list)) else [tb])]
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sb = ort.InferenceSession(str(bb_onnx), so, providers=["CPUExecutionProvider"])
    ob = sb.run(None, {sb.get_inputs()[0].name: x.numpy()})
    res["backbone_only_torch_cpu_vs_ort_cpu_opt_disabled"] = [
        {"shape": list(a.shape), "max_abs_err": float(np.abs(a - b).max()), "mean_abs_err": float(np.abs(a - b).mean()),
         "ref_abs_mean": float(np.abs(a).mean())}
        for a, b in zip(tb, ob)
    ]

    # Two-stage query selection: compare the TopK proposal index SETS (torch.topk hook vs ONNX TopK node outputs).
    import onnx

    recorded = []
    orig_topk = torch.topk

    def rec_topk(*a, **kw):
        out_ = orig_topk(*a, **kw)
        recorded.append((out_.values.detach().numpy().copy(), out_.indices.detach().numpy().copy()))
        return out_

    torch.topk = rec_topk
    try:
        g.model.cpu()
        with torch.no_grad():
            g.model(x)
    finally:
        torch.topk = orig_topk
    mo = onnx.load(args.onnx)
    topk_nodes = [n for n in mo.graph.node if n.op_type == "TopK"]
    for n in topk_nodes:
        mo.graph.output.extend([onnx.ValueInfoProto(name=n.output[0]), onnx.ValueInfoProto(name=n.output[1])])
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    st = ort.InferenceSession(mo.SerializeToString(), so, providers=["CPUExecutionProvider"])
    ot = st.run(None, {st.get_inputs()[0].name: x.numpy()})[2:]
    topk_cmp = []
    for i, n in enumerate(topk_nodes):
        o_val, o_idx = ot[2 * i], ot[2 * i + 1]
        entry = {"onnx_node": n.name, "onnx_shape": list(o_idx.shape)}
        if i < len(recorded):
            t_val, t_idx = recorded[i]
            st_, so_ = set(t_idx.reshape(-1).tolist()), set(o_idx.reshape(-1).tolist())
            entry.update({
                "torch_shape": list(t_idx.shape),
                "same_order": bool(np.array_equal(t_idx, o_idx)),
                "set_difference_size": len(st_ ^ so_) // 2,
                "positions_with_different_index": int((t_idx != o_idx).sum()),
                "first_differing_rank": int(np.argmax((t_idx != o_idx).reshape(-1))) if (t_idx != o_idx).any() else None,
                "min_gap_between_consecutive_topk_values_torch": float(np.abs(np.diff(t_val.reshape(-1))).min()),
                "kth_value_torch": float(t_val.reshape(-1)[-1]),
                "kth_value_onnx": float(o_val.reshape(-1)[-1]),
                "max_abs_err_topk_values": float(np.abs(np.sort(t_val.reshape(-1)) - np.sort(o_val.reshape(-1))).max()),
            })
        topk_cmp.append(entry)
    res["topk_query_selection"] = {"n_torch_topk_calls": len(recorded), "nodes": topk_cmp}

    # Causality check: re-run torch with the ONNX TopK ORDER forced (same proposals, ONNX ranking), compare to ORT.
    if len(topk_nodes) == 1 and len(recorded) == 1:
        o_idx = torch.from_numpy(ot[1]).long()

        def forced_topk(inp, k, *a, **kw):
            dim = kw.get("dim", a[0] if a else -1)
            return torch.return_types.topk((torch.gather(inp, dim, o_idx), o_idx))

        torch.topk = forced_topk
        try:
            with torch.no_grad():
                t_forced = [t.numpy()[0] for t in g.model(x)]
        finally:
            torch.topk = orig_topk
        o_noopt = run_ort(ort.GraphOptimizationLevel.ORT_DISABLE_ALL)
        res["torch_cpu_with_onnx_topk_order_vs_ort_cpu_opt_disabled"] = {
            "same_index_max_abs_err_boxes": float(np.abs(t_forced[0] - o_noopt[0]).max()),
            "same_index_max_abs_err_logits": float(np.abs(t_forced[1] - o_noopt[1]).max()),
            "same_index_mean_abs_err_logits": float(np.abs(t_forced[1] - o_noopt[1]).mean()),
        }

    out = Path(f"results/export/{Path(args.onnx).stem}_diag_numerics.json")
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
