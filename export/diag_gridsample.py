"""Isolate the GridSample op (used by RF-DETR's multi-scale deformable attention in its ONNX path):
torch.nn.functional.grid_sample vs onnxruntime CPU GridSample, same inputs, same settings as rfdetr.
"""

import io
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F


class GS(torch.nn.Module):
    def __init__(self, align_corners: bool):
        super().__init__()
        self.ac = align_corners

    def forward(self, v, grid):
        return F.grid_sample(v, grid, mode="bilinear", padding_mode="zeros", align_corners=self.ac)


def main() -> None:
    torch.manual_seed(0)
    res = {}
    # RF-DETR Nano: 24x24 feature map, 16 heads x 16 dims, 300 queries x 2 points (shape approximates real use)
    v = torch.randn(16, 16, 24, 24)
    for name, grid in {
        "inside_[-0.95,0.95]": torch.rand(16, 300, 2, 2) * 1.9 - 0.95,
        "incl_border_[-1.1,1.1]": torch.rand(16, 300, 2, 2) * 2.2 - 1.1,
    }.items():
        for ac in (False, True):
            m = GS(ac)
            ref = m(v, grid).numpy()
            buf = io.BytesIO()
            torch.onnx.export(m, (v, grid), buf, opset_version=17, input_names=["v", "g"], dynamo=False)
            so = ort.SessionOptions()
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            s = ort.InferenceSession(buf.getvalue(), so, providers=["CPUExecutionProvider"])
            got = s.run(None, {"v": v.numpy(), "g": grid.numpy()})[0]
            d = np.abs(ref - got)
            res[f"{name}_align_corners={ac}"] = {"max_abs_err": float(d.max()), "mean_abs_err": float(d.mean())}
    out = Path("results/export/diag_gridsample.json")
    out.write_text(json.dumps({"onnxruntime": ort.__version__, "torch": torch.__version__, "cases": res}, indent=2))
    print(out.read_text())


if __name__ == "__main__":
    main()
