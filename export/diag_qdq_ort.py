"""Inspect raw outputs of the Q/DQ ONNX on ORT CPU (graph opts disabled) on the test image."""

import json
import sys

import numpy as np
import onnxruntime as ort
from rfdetr.export.prepare import make_infer_image

onnx_path = sys.argv[1]
x = make_infer_image("data/samples/000000039769.jpg", (384, 384), 1, device="cpu").numpy()
so = ort.SessionOptions()
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
s = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
print("inputs", [(i.name, i.type) for i in s.get_inputs()], "outputs", [(o.name, o.type) for o in s.get_outputs()])
for o, v in zip(s.get_outputs(), s.run(None, {s.get_inputs()[0].name: x})):
    v = v.astype(np.float32)
    print(o.name, json.dumps({"nan": int(np.isnan(v).sum()), "inf": int(np.isinf(v).sum()),
                              "min": float(np.nanmin(v)), "max": float(np.nanmax(v)), "mean": float(np.nanmean(v))}))
