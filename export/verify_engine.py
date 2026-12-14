"""Quick sanity check of a TensorRT engine on the test image against the FP32 ONNX (ORT CPU).

Not an accuracy measurement (that is COCO val2017 mAP, step 5): it checks that the engine produces the same
confident detections. Raw-tensor errors are reported same-index (subject to the two-stage TopK tie re-ordering
documented in results/export/*diag_numerics.json) and on the confident queries only.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import tensorrt as trt
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.rfdetr_io import box_iou, postprocess  # noqa: E402

TRT2TORCH = {trt.float32: torch.float32, trt.float16: torch.float16, trt.int32: torch.int32,
             trt.int64: torch.int64, trt.bool: torch.bool, trt.int8: torch.int8}


def run_engine(engine_path: str, x: np.ndarray) -> dict[str, np.ndarray]:
    logger = trt.Logger(trt.Logger.WARNING)
    with open(engine_path, "rb") as f:
        engine = trt.Runtime(logger).deserialize_cuda_engine(f.read())
    ctx = engine.create_execution_context()
    bufs, outs = {}, {}
    for i in range(engine.num_io_tensors):
        name = engine.get_tensor_name(i)
        shape = tuple(engine.get_tensor_shape(name))
        dt = TRT2TORCH[engine.get_tensor_dtype(name)]
        if engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
            t = torch.from_numpy(x).to("cuda", dtype=dt).contiguous()
        else:
            t = torch.empty(shape, dtype=dt, device="cuda")
            outs[name] = t
        bufs[name] = t
        ctx.set_tensor_address(name, t.data_ptr())
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        ok = ctx.execute_async_v3(stream.cuda_stream)
    stream.synchronize()
    assert ok, "execute_async_v3 failed"
    io = {engine.get_tensor_name(i): str(engine.get_tensor_dtype(engine.get_tensor_name(i)))
          for i in range(engine.num_io_tensors)}
    return {k: v.float().cpu().numpy() for k, v in outs.items()}, io


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--onnx-fp32", default="data/models/rfdetr-nano_b1_op17.onnx",
                    help="reference ONNX run on ORT CPU (FP32 by default; can be the Q/DQ model)")
    ap.add_argument("--image", default="data/samples/000000039769.jpg")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--out", default=None)
    ap.add_argument("--ort-no-opt", action="store_true",
                    help="ORT_DISABLE_ALL (needed for the FP16 Q/DQ graph: ORT CPU fusion to QLinear* rejects FP16 scales)")
    args = ap.parse_args()

    from PIL import Image
    from rfdetr.export.prepare import make_infer_image

    x = make_infer_image(args.image, (384, 384), 1, device="cpu").numpy()
    img = Image.open(args.image)
    hw = (img.height, img.width)

    so = ort.SessionOptions()
    if args.ort_no_opt:
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(args.onnx_fp32, so, providers=["CPUExecutionProvider"])
    ref = dict(zip([o.name for o in sess.get_outputs()], sess.run(None, {"input": x})))
    got, io_dtypes = run_engine(args.engine, x)

    d_ref = postprocess(ref["dets"][0], ref["labels"][0], hw, threshold=args.threshold)
    d_got = postprocess(got["dets"][0], got["labels"][0], hw, threshold=args.threshold)
    matches = []
    if len(d_ref["boxes"]) and len(d_got["boxes"]):
        iou = box_iou(d_ref["boxes"], d_got["boxes"])
        for i in range(len(d_ref["boxes"])):
            j = int(iou[i].argmax())
            matches.append({"class_ref": int(d_ref["labels"][i]), "class_trt": int(d_got["labels"][j]),
                            "iou": round(float(iou[i, j]), 5),
                            "score_ref": round(float(d_ref["scores"][i]), 4),
                            "score_trt": round(float(d_got["scores"][j]), 4)})
    raw = {name: {"same_index_max_abs_err": float(np.abs(ref[name] - got[name]).max()),
                  "same_index_mean_abs_err": float(np.abs(ref[name] - got[name]).mean())} for name in ref}
    ok = (len(d_ref["boxes"]) == len(d_got["boxes"]) and len(matches) > 0
          and all(m["class_ref"] == m["class_trt"] for m in matches) and min(m["iou"] for m in matches) > 0.95)
    res = {
        "engine": args.engine,
        "reference": f"{args.onnx_fp32} on ORT {ort.__version__} CPU" + (" (graph opts disabled)" if args.ort_no_opt else ""),
        "tensorrt": trt.__version__,
        "engine_io_dtypes": io_dtypes,
        "image": args.image,
        "threshold": args.threshold,
        "n_ref": int(len(d_ref["boxes"])),
        "n_trt": int(len(d_got["boxes"])),
        "matches": matches,
        "min_iou": min((m["iou"] for m in matches), default=None),
        "max_abs_score_delta": max((abs(m["score_ref"] - m["score_trt"]) for m in matches), default=None),
        "raw_outputs": raw,
        "verdict": "PASS" if ok else "CHECK",
        "pass_criteria": "same #dets above threshold, same classes, min IoU > 0.95 (sanity check, not accuracy)",
    }
    out = Path(args.out) if args.out else Path("results/engines") / f"{Path(args.engine).stem}_verify.json"
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "raw_outputs"}, indent=2))


if __name__ == "__main__":
    main()
