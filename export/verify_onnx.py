"""Check that the ONNX graph matches PyTorch on a real image.

Two independent comparisons:
 A. raw tensors: the exact module rfdetr traces (rfdetr.export.prepare.prepare_export_graph, FP32 on CPU)
    vs onnxruntime CPUExecutionProvider, same preprocessed input -> max/mean abs error on boxes and logits,
    reported as-is AND with the two-stage TopK query order aligned (see comment below).
 B. decoded detections: ONNX + bench.rfdetr_io.postprocess vs the public RFDETRNano.predict() (GPU)
    -> same classes, box IoU, score delta, above the threshold.
"""

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.rfdetr_io import box_iou, postprocess  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--image", default="data/samples/000000039769.jpg")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from PIL import Image
    from rfdetr import RFDETRNano
    from rfdetr.export._backend import _switch_to_export_mode  # private, pinned rfdetr==1.13.2
    from rfdetr.export.prepare import make_infer_image, prepare_export_graph

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    m_onnx = onnx.load(args.onnx)
    in_shape = [d.dim_value for d in m_onnx.graph.input[0].type.tensor_type.shape.dim]
    batch, _, H, W = in_shape
    out_names = [o.name for o in m_onnx.graph.output]

    model = RFDETRNano()
    # Input exactly as rfdetr builds it for export/predict: ToImage -> float [0,1] -> Resize (no antialias) -> Normalize
    x = make_infer_image(args.image, (H, W), batch, device="cpu")

    # --- A. raw tensors, traced module in FP32 on CPU vs ORT CPU
    ref_module = copy.deepcopy(model.model.model)
    graph = prepare_export_graph(
        ref_module, model.model_config, shape=(H, W), device="cpu", infer_dir=args.image, batch_size=batch
    )
    # Same sequence as rfdetr 1.13.2 export/base.py: prepare_export_graph -> _switch_to_export_mode(graph.model)
    _switch_to_export_mode(graph.model)
    with torch.no_grad():
        ref = graph.model(x)
    assert isinstance(ref, (tuple, list)) and len(ref) == len(out_names), type(ref)
    ref = [t.numpy() for t in ref]

    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    got = sess.run(None, {sess.get_inputs()[0].name: x.numpy()})

    raw = {"same_index": {}, "topk_order_aligned": {}}
    for name, r, g in zip(out_names, ref, got):
        d = np.abs(r.astype(np.float64) - g.astype(np.float64))
        raw["same_index"][name] = {
            "shape": list(g.shape),
            "max_abs_err": float(d.max()),
            "mean_abs_err": float(d.mean()),
        }

    # RF-DETR is two-stage: decoder query i = (i-th TopK encoder proposal, learned query embedding i). Two proposals
    # whose scores tie to ~1e-6 can swap rank between FP32 backends, which re-pairs them with different learned
    # embeddings and, through decoder self-attention, nudges every query. That is not an export error (see
    # export/diag_numerics.py). So the raw-tensor criterion re-runs torch with the ONNX TopK order forced.
    m_aug = onnx.load(args.onnx)
    topk_nodes = [n for n in m_aug.graph.node if n.op_type == "TopK"]
    assert len(topk_nodes) == 1, f"expected 1 TopK node, got {len(topk_nodes)}"
    m_aug.graph.output.extend([onnx.ValueInfoProto(name=topk_nodes[0].output[1])])
    s_aug = ort.InferenceSession(m_aug.SerializeToString(), providers=["CPUExecutionProvider"])
    onnx_topk_idx = s_aug.run([topk_nodes[0].output[1]], {s_aug.get_inputs()[0].name: x.numpy()})[0]

    captured = []
    orig_topk = torch.topk

    def forced_topk(inp, k, *a, **kw):
        dim = kw.get("dim", a[0] if a else -1)
        res_ = orig_topk(inp, k, *a, **kw)
        captured.append(res_.indices.numpy().copy())
        idx = torch.from_numpy(onnx_topk_idx).long()
        return torch.return_types.topk((torch.gather(inp, dim, idx), idx))

    torch.topk = forced_topk
    try:
        with torch.no_grad():
            ref_aligned = [t.numpy() for t in graph.model(x)]
    finally:
        torch.topk = orig_topk
    torch_idx = captured[0]
    raw["topk_order_aligned"]["topk_positions_differing_torch_vs_onnx"] = int((torch_idx != onnx_topk_idx).sum())
    raw["topk_order_aligned"]["topk_same_set"] = bool(
        all(set(a.tolist()) == set(b.tolist()) for a, b in zip(torch_idx, onnx_topk_idx))
    )
    for name, r, g in zip(out_names, ref_aligned, got):
        d = np.abs(r.astype(np.float64) - g.astype(np.float64))
        raw["topk_order_aligned"][name] = {"max_abs_err": float(d.max()), "mean_abs_err": float(d.mean())}

    # --- B. decoded detections vs public predict()
    img = Image.open(args.image).convert("RGB")
    orig_hw = (img.height, img.width)
    dets_onnx = postprocess(got[out_names.index("dets")][0], got[out_names.index("labels")][0], orig_hw,
                            threshold=args.threshold)
    sv = model.predict(img, threshold=args.threshold)
    pt_boxes = np.asarray(sv.xyxy, dtype=np.float32)
    pt_cls = np.asarray(sv.class_id)
    pt_conf = np.asarray(sv.confidence)
    matches = []
    if len(pt_boxes) and len(dets_onnx["boxes"]):
        iou = box_iou(dets_onnx["boxes"], pt_boxes)
        for i in range(len(dets_onnx["boxes"])):
            j = int(iou[i].argmax())
            matches.append({
                "onnx_class": int(dets_onnx["labels"][i]), "torch_class": int(pt_cls[j]),
                "iou": round(float(iou[i, j]), 5),
                "score_onnx": round(float(dets_onnx["scores"][i]), 5), "score_torch": round(float(pt_conf[j]), 5),
            })
    decoded = {
        "threshold": args.threshold,
        "n_onnx": int(len(dets_onnx["boxes"])),
        "n_torch_predict": int(len(pt_boxes)),
        "matches": matches,
        "all_classes_equal": bool(matches) and all(mm["onnx_class"] == mm["torch_class"] for mm in matches),
        "min_iou": min((mm["iou"] for mm in matches), default=None),
        "max_abs_score_delta": max((abs(mm["score_onnx"] - mm["score_torch"]) for mm in matches), default=None),
        "note": "torch side is RFDETRNano.predict() on CUDA (TF32 disabled), onnx side is ORT CPU FP32",
    }

    ok = (
        raw["topk_order_aligned"]["topk_same_set"]
        and all(raw["topk_order_aligned"][n]["max_abs_err"] < 1e-3 for n in out_names)
        and decoded["n_onnx"] == decoded["n_torch_predict"]
        and decoded["all_classes_equal"]
        and decoded["min_iou"] is not None and decoded["min_iou"] > 0.99
    )
    res = {
        "onnx": args.onnx,
        "image": args.image,
        "input_shape": in_shape,
        "onnxruntime": ort.__version__,
        "A_raw_tensors_traced_module_cpu_fp32_vs_ort_cpu": raw,
        "B_decoded_vs_rfdetr_predict": decoded,
        "verdict": "PASS" if ok else "CHECK",
        "pass_criteria": "raw outputs: same TopK proposal set and max abs err < 1e-3 with TopK order aligned; decoded: same #dets and "
        "classes, min IoU > 0.99",
    }
    out = Path(args.out or f"results/export/{Path(args.onnx).stem}_verify.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
