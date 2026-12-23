"""The v1 pipeline cut into steps, so that two frames can be in flight (needs torch and TensorRT: container only).

Same engine, context, CUDA stream, preprocessing and post-processing code as bench/worker_e2e.py. What a slot owns: the
pinned input buffer, the pinned output buffers and the CUDA events. The device buffers are shared: all the GPU work goes
to one stream, in order, so frame i + 1 cannot touch them before frame i has copied its outputs to its slot.

Two options, off by default (protocol, A13 and A14):
  pre="float_resize"  resize before normalizing: same maths in 3 kernels instead of 6 (bench/preprocess_variants.py)
  capture_graph()     from then on, inference is one CUDA graph launch. Captured once, after the prewarm, on the same stream
                      and the same device buffers; preprocessing and output copies stay outside the graph
"""

from __future__ import annotations

import zlib

import numpy as np
import torch

from bench.preprocess_variants import Variants
from bench.rfdetr_io import postprocess
from bench.worker_e2e import Pipeline


class Slot:
    def __init__(self, max_bytes: int, h_out: dict[str, torch.Tensor]):
        self.h_stage = torch.empty(max_bytes, dtype=torch.uint8, pin_memory=True)
        self.h_stage_np = self.h_stage.numpy()
        self.h_out = {k: torch.empty_like(v, pin_memory=True) for k, v in h_out.items()}
        self.ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
        self.hw = (0, 0)
        self.ok = False


class SlotPipeline(Pipeline):
    def __init__(self, engine_path: str, imgs: list[np.ndarray], n_slots: int, threshold: float, num_select: int,
                 pre: str = "v1"):
        hw = (max(i.shape[0] for i in imgs), max(i.shape[1] for i in imgs))
        super().__init__(engine_path, hw, threshold, num_select)
        self.imgs = imgs
        self.addresses = {self.in_name: self.d_in.data_ptr(), **{k: t.data_ptr() for k, t in self.d_out.items()}}
        self.slots = [Slot(hw[0] * hw[1] * 3, self.h_out) for _ in range(n_slots)]
        self.prev_end: torch.cuda.Event | None = None
        self.fill_input = {"v1": lambda h, w: self.d_in[0].copy_(self.preprocess_gpu(h, w)),
                           "float_resize": Variants(self).float_resize}[pre]
        self.graph: torch.cuda.CUDAGraph | None = None

    def capture_graph(self) -> dict:
        """No frame may be in flight. The addresses given to TensorRT in Pipeline.__init__ never change afterwards."""
        self.stream.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=self.stream, capture_error_mode="thread_local"):
            ok = self.ctx.execute_async_v3(self.stream.cuda_stream)
        if not ok:
            raise RuntimeError("execute_async_v3 failed during the capture")
        self.graph = g
        return {"captured": "execute_async_v3 only", "input_address_fixed": self.d_in.data_ptr() == self.addresses[self.in_name],
                "output_addresses_fixed": all(t.data_ptr() == self.addresses[k] for k, t in self.d_out.items())}

    def copy(self, s: Slot, img_idx: int) -> None:
        img = self.imgs[img_idx]
        s.hw = img.shape[:2]
        s.h_stage_np[: img.size] = img.reshape(-1)

    def launch(self, s: Slot) -> None:
        self.h_stage = s.h_stage  # read by preprocess_gpu; only the launching thread uses it
        with torch.cuda.stream(self.stream):
            s.ev[0].record()
            self.fill_input(*s.hw)
            s.ev[1].record()
            if self.graph is None:
                s.ok = self.ctx.execute_async_v3(self.stream.cuda_stream)
            else:
                self.graph.replay()  # raises on failure
                s.ok = True
            s.ev[2].record()
            for k, d in self.d_out.items():
                s.h_out[k].copy_(d, non_blocking=True)
            s.ev[3].record()

    def one(self, img: np.ndarray) -> dict:
        """One image in flight, start to end (reference detections, COCO). The image may be smaller than the first ones."""
        self.imgs, s = [img], self.slots[0]
        self.copy(s, 0)
        self.launch(s)
        self.wait(s)
        return self.post(s)

    def wait(self, s: Slot) -> None:
        s.ev[3].synchronize()

    def post(self, s: Slot) -> dict:
        if not s.ok:
            raise RuntimeError("execute_async_v3 failed")
        return postprocess(s.h_out["dets"][0].float().numpy(), s.h_out["labels"][0].float().numpy(), s.hw,
                           num_select=self.num_select, threshold=self.threshold)

    def gpu_times(self, s: Slot) -> tuple[float, float, float, float]:
        """pre, infer, d2h, and the time the stream was idle before this frame (ms). Call before releasing the slot,
        in frame order: the end event of this frame is kept for the next call and the older one goes to the slot."""
        gap = self.prev_end.elapsed_time(s.ev[0]) if self.prev_end else 0.0
        out = tuple(s.ev[i].elapsed_time(s.ev[i + 1]) for i in range(3))
        s.ev[3], self.prev_end = self.prev_end or torch.cuda.Event(enable_timing=True), s.ev[3]
        return *out, gap

    @staticmethod
    def digest(dets: dict) -> tuple[int, int]:
        """Number of detections and CRC32 of their boxes, scores and labels: equal digests mean identical outputs."""
        crc = 0
        for k in ("boxes", "scores", "labels"):
            crc = zlib.crc32(np.ascontiguousarray(dets[k]).tobytes(), crc)
        return len(dets["scores"]), crc
