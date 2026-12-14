"""End-to-end single-stream latency (runs in the container, launched by bench/run.py).

Bounds (also written into every result JSON, see E2E_DEFINITION):
  START: a decoded RGB uint8 HxWx3 image already in (pageable) host memory.
  END:   detections (boxes xyxy in original-image pixels, scores, labels) as numpy arrays in host memory.
  Not included: video decode / capture, display, result transport.

Pipeline (one CUDA stream, synchronous per image, batch 1):
  1. copy   host memcpy into a pre-allocated pinned staging buffer                      (CPU, perf_counter)
  2. pre    H2D uint8 -> float [0,1] -> resize 384x384 bilinear, no antialias -> ImageNet normalize (GPU)
            = rfdetr make_infer_image (ToImage, ToDtype(scale), Resize(antialias=False), Normalize), run on GPU
  3. infer  TensorRT execute_async_v3                                                    (GPU, CUDA events)
  4. d2h    raw outputs (dets [1,300,4], labels [1,300,91]) -> pinned host buffers, then stream sync
  5. post   sigmoid, top-300 over 300x91, cxcywh -> xyxy in original pixels, score threshold   (CPU numpy)
total = perf_counter from step 1 start to step 5 end. GPU stage times come from CUDA events on the same stream.
"""

from __future__ import annotations

import argparse
import glob
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np
import tensorrt as trt
import torch
import torchvision.transforms.v2.functional as TF

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.rfdetr_io import IMAGENET_MEAN, IMAGENET_STD, postprocess  # noqa: E402
from bench.stats import summarize_ms  # noqa: E402
from bench.sysinfo import container_metadata  # noqa: E402

E2E_DEFINITION = {
    "start": "decoded RGB uint8 HxWx3 image in pageable host memory (decode NOT included)",
    "end": "detections (xyxy boxes in original pixels, scores, labels) as numpy arrays in host memory",
    "stages": ["copy: memcpy to pinned staging (CPU)",
               "pre: H2D uint8 + to float + resize 384 bilinear no-antialias + ImageNet normalize (GPU)",
               "infer: TensorRT execute_async_v3 (GPU)",
               "d2h: raw outputs to pinned host + stream sync",
               "post: sigmoid + top-300 + box decode + threshold (CPU numpy)"],
    "concurrency": "1 stream, 1 image in flight, batch 1 (latency regime, no pipelining)",
    "excluded": ["video decode / capture", "display", "result transport"],
}

TRT2TORCH = {trt.float32: torch.float32, trt.float16: torch.float16, trt.int32: torch.int32,
             trt.int64: torch.int64, trt.bool: torch.bool, trt.int8: torch.int8}


def load_images(pattern: str, limit: int, input_hw: tuple[int, int] | None) -> tuple[list[np.ndarray], list[str]]:
    from PIL import Image
    from rfdetr.export._runtime.preprocess import load_upright_rgb  # loader used by make_infer_image

    paths = sorted(glob.glob(pattern))[:limit]
    if not paths:
        raise SystemExit(f"no image matches {pattern}")
    imgs = []
    for p in paths:
        im = load_upright_rgb(p)
        if input_hw:
            im = im.resize((input_hw[1], input_hw[0]), Image.BILINEAR)
        imgs.append(np.ascontiguousarray(np.asarray(im.convert("RGB"), dtype=np.uint8)))
    return imgs, paths


class Pipeline:
    def __init__(self, engine_path: str, max_hw: tuple[int, int], threshold: float | None, num_select: int):
        self.threshold, self.num_select = threshold, num_select
        logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f:
            self.engine = trt.Runtime(logger).deserialize_cuda_engine(f.read())
        self.ctx = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()
        self.d_out, self.h_out = {}, {}
        self.io_dtypes = {}
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            dt = TRT2TORCH[self.engine.get_tensor_dtype(name)]
            self.io_dtypes[name] = str(dt)
            t = torch.empty(shape, dtype=dt, device="cuda")
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.d_in, self.in_name = t, name
            else:
                self.d_out[name] = t
                self.h_out[name] = torch.empty(shape, dtype=dt, pin_memory=True)
            self.ctx.set_tensor_address(name, t.data_ptr())
        self.in_hw = tuple(self.d_in.shape[2:])
        H, W = max_hw
        self.h_stage = torch.empty(H * W * 3, dtype=torch.uint8, pin_memory=True)
        self.h_stage_np = self.h_stage.numpy()
        self.d_stage = torch.empty(H * W * 3, dtype=torch.uint8, device="cuda")
        self.mean = torch.tensor(IMAGENET_MEAN, device="cuda").view(3, 1, 1)
        self.std = torch.tensor(IMAGENET_STD, device="cuda").view(3, 1, 1)
        self.ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)]

    def preprocess_gpu(self, h: int, w: int) -> torch.Tensor:
        n = h * w * 3
        self.d_stage[:n].copy_(self.h_stage[:n], non_blocking=True)
        x = self.d_stage[:n].view(h, w, 3).permute(2, 0, 1).to(torch.float32).div_(255.0)
        x = TF.resize(x, list(self.in_hw), antialias=False)
        return (x - self.mean) / self.std

    def __call__(self, img: np.ndarray) -> tuple[dict, dict]:
        t0 = time.perf_counter()
        h, w, _ = img.shape
        self.h_stage_np[: h * w * 3] = img.reshape(-1)
        t1 = time.perf_counter()
        with torch.cuda.stream(self.stream):
            self.ev[0].record()
            x = self.preprocess_gpu(h, w)
            self.d_in[0].copy_(x)
            self.ev[1].record()
            ok = self.ctx.execute_async_v3(self.stream.cuda_stream)
            self.ev[2].record()
            for k, d in self.d_out.items():
                self.h_out[k].copy_(d, non_blocking=True)
            self.ev[3].record()
        self.ev[3].synchronize()
        t2 = time.perf_counter()
        dets = postprocess(self.h_out["dets"][0].float().numpy(), self.h_out["labels"][0].float().numpy(),
                           (h, w), num_select=self.num_select, threshold=self.threshold)
        t3 = time.perf_counter()
        if not ok:
            raise RuntimeError("execute_async_v3 failed")
        st = {"total": (t3 - t0) * 1e3, "copy": (t1 - t0) * 1e3,
              "pre": self.ev[0].elapsed_time(self.ev[1]), "infer": self.ev[1].elapsed_time(self.ev[2]),
              "d2h": self.ev[2].elapsed_time(self.ev[3]), "post": (t3 - t2) * 1e3,
              "launch_to_sync": (t2 - t1) * 1e3}
        return dets, st


    def run_tensor(self, x: torch.Tensor, orig_hw: tuple[int, int]) -> dict:
        """Inference + post-processing on an already preprocessed [3,H,W] float tensor (used by eval/coco_map.py)."""
        with torch.cuda.stream(self.stream):
            self.d_in[0].copy_(x, non_blocking=False)
            if not self.ctx.execute_async_v3(self.stream.cuda_stream):
                raise RuntimeError("execute_async_v3 failed")
            for k, d in self.d_out.items():
                self.h_out[k].copy_(d, non_blocking=True)
        self.stream.synchronize()
        return postprocess(self.h_out["dets"][0].float().numpy(), self.h_out["labels"][0].float().numpy(),
                           orig_hw, num_select=self.num_select, threshold=self.threshold)


def check_preprocess(pipe: Pipeline, path: str, img: np.ndarray) -> float:
    """Max |GPU preprocess - rfdetr make_infer_image (CPU)| on the first image (decoded at native size)."""
    from rfdetr.export.prepare import make_infer_image

    ref = make_infer_image(path, pipe.in_hw, 1, device="cpu")[0]
    h, w, _ = img.shape
    pipe.h_stage_np[: h * w * 3] = img.reshape(-1)
    with torch.cuda.stream(pipe.stream):
        x = pipe.preprocess_gpu(h, w)
    pipe.stream.synchronize()
    return float((x.cpu() - ref).abs().max())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--images", default="data/samples/*.jpg", help="glob of input images (decoded before timing)")
    ap.add_argument("--limit", type=int, default=64)
    ap.add_argument("--input-hw", default=None, help="resize decoded images to HxW before timing, e.g. 1080x1920")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--num-select", type=int, default=300)
    ap.add_argument("--warmup-s", type=float, default=10)
    ap.add_argument("--duration-s", type=float, default=60)
    ap.add_argument("--min-iters", type=int, default=1000)
    ap.add_argument("--out", required=True, help="output prefix (writes <out>.json and <out>.latency.csv.gz)")
    args = ap.parse_args()

    input_hw = tuple(int(v) for v in args.input_hw.split("x")) if args.input_hw else None
    imgs, paths = load_images(args.images, args.limit, input_hw)
    max_hw = (max(i.shape[0] for i in imgs), max(i.shape[1] for i in imgs))
    pipe = Pipeline(args.engine, max_hw, args.threshold, args.num_select)
    pre_check = None if input_hw else check_preprocess(pipe, paths[0], imgs[0])

    n = len(imgs)
    t_end_warm = time.time() + args.warmup_s
    i = 0
    while time.time() < t_end_warm:
        pipe(imgs[i % n])
        i += 1
    n_warm = i

    rows = []
    t_start = time.time()
    t_stop = t_start + args.duration_s
    i = 0
    while time.time() < t_stop or i < args.min_iters:
        _, st = pipe(imgs[i % n])
        rows.append(st)
        i += 1
    t_end = time.time()
    last, _ = pipe(imgs[0])

    out = Path(args.out)
    keys = list(rows[0])
    with gzip.open(out.with_name(out.name + ".latency.csv.gz"), "wt") as f:
        f.write("iter," + ",".join(f"{k}_ms" for k in keys) + "\n")
        for j, r in enumerate(rows):
            f.write(f"{j}," + ",".join(f"{r[k]:.4f}" for k in keys) + "\n")
    res = {
        "kind": "e2e",
        "definition": E2E_DEFINITION,
        "engine": args.engine,
        "engine_io_dtypes": pipe.io_dtypes,
        "container": container_metadata(),
        "inputs": {"glob": args.images, "n_images": n, "first": paths[0],
                   "shapes_hw": sorted({f"{im.shape[0]}x{im.shape[1]}" for im in imgs}),
                   "resized_to": args.input_hw},
        "threshold": args.threshold,
        "num_select": args.num_select,
        "preprocess_check_max_abs_diff_vs_rfdetr": pre_check,
        "torch_num_threads": torch.get_num_threads(),
        "n_warmup_iters": n_warm,
        "window_start_unix": t_start,
        "window_end_unix": t_end,
        "window_s": t_end - t_start,
        "n_images": len(rows),
        "throughput_img_s": len(rows) / (t_end - t_start),
        "latency_ms": {k: summarize_ms([r[k] for r in rows]) for k in keys},
        "sample_output_first_image": {"n_dets": int(len(last["scores"])),
                                      "labels": [int(v) for v in last["labels"]],
                                      "scores": [round(float(v), 4) for v in last["scores"]]},
    }
    out.with_name(out.name + ".json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ("n_images", "window_s", "throughput_img_s",
                                          "preprocess_check_max_abs_diff_vs_rfdetr")}, indent=1))
    print(json.dumps({k: {p: round(v[p], 3) for p in ("p50", "p90", "p99")} for k, v in res["latency_ms"].items()}))


if __name__ == "__main__":
    main()
