"""Micro-benchmark of the GPU preprocessing stage: current order vs resize-before-normalize (runs in the container).

Times the same span as the 'pre' stage of bench/worker_e2e.py (CUDA events around H2D uint8 copy -> engine input
buffer filled) for three variants, on the same 1080x1920 inputs as the main e2e matrix:
  current          = Pipeline.preprocess_gpu + copy into the engine input (what the main matrix measured):
                     H2D, uint8 -> float32 /255 at full resolution, resize 384, (x - mean) / std, copy to input
  float_resize     = H2D, uint8 -> float32 at full resolution, resize 384, one fused affine (x/255 - mean)/std
                     written into the engine input (same maths: resize and the affine map commute)
  uint8_resize     = H2D, resize 384 on the uint8 tensor, uint8 -> float32 at 384x384, fused affine into the input
                     (NOT the same maths: the resized values are rounded to uint8; max diff is recorded)
Variants are interleaved image by image to cancel drift. CUDA kernels and memcpys per call are counted with
torch.profiler when available. Writes results/preprocess/variants.json.
Usage: ./docker/run.sh python3 bench/preprocess_variants.py --engine data/engines/<fp16>.engine \
           --images 'data/coco/val2017_dl/val2017/*.jpg' --limit 16 --input-hw 1080x1920
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.v2.functional as TF

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.stats import summarize_ms  # noqa: E402
from bench.sysinfo import clocks_snapshot, container_metadata  # noqa: E402
from bench.worker_e2e import Pipeline, load_images  # noqa: E402


def read_sys(p: str) -> str | None:
    try:
        return Path(p).read_text().strip()
    except OSError:
        return None


def check_clocks(expect: str, when: str) -> dict:
    """Snapshot clocks (same sysfs inference as bench/run.py) and refuse if jetson_clocks is not as expected."""
    snap = clocks_snapshot()
    active = snap["jetson_clocks"]["inferred_active"]
    if expect != "any" and active != (expect == "on"):
        raise SystemExit(f"jetson_clocks inferred_active={active} at {when}, expected {expect}")
    return snap


def clocks_state() -> dict:
    g = "/sys/class/devfreq/17000000.gpu"
    return {"gpu_governor": read_sys(f"{g}/governor"), "gpu_min_hz": read_sys(f"{g}/min_freq"),
            "gpu_max_hz": read_sys(f"{g}/max_freq"), "gpu_cur_hz": read_sys(f"{g}/cur_freq"),
            "cpu0_min_khz": read_sys("/sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq"),
            "cpu0_max_khz": read_sys("/sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq")}


class Variants:
    def __init__(self, pipe: Pipeline):
        self.p = pipe
        mean = torch.tensor([0.485, 0.456, 0.406], device="cuda").view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device="cuda").view(3, 1, 1)
        self.scale = (1.0 / (255.0 * std)).contiguous()   # x_uint8_scale * scale + bias == (x/255 - mean)/std
        self.bias = (-mean / std).contiguous()

    def _h2d(self, h: int, w: int) -> torch.Tensor:
        n = h * w * 3
        self.p.d_stage[:n].copy_(self.p.h_stage[:n], non_blocking=True)
        return self.p.d_stage[:n].view(h, w, 3).permute(2, 0, 1)

    def current(self, h: int, w: int) -> None:
        self.p.d_in[0].copy_(self.p.preprocess_gpu(h, w))

    def float_resize(self, h: int, w: int) -> None:
        x = TF.resize(self._h2d(h, w).to(torch.float32), list(self.p.in_hw), antialias=False)
        torch.addcmul(self.bias, x, self.scale, out=self.p.d_in[0])

    def uint8_resize(self, h: int, w: int) -> None:
        x = TF.resize(self._h2d(h, w), list(self.p.in_hw), antialias=False)
        torch.addcmul(self.bias, x.to(torch.float32), self.scale, out=self.p.d_in[0])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--limit", type=int, default=16)
    ap.add_argument("--input-hw", default="1080x1920")
    ap.add_argument("--warmup", type=int, default=300, help="calls per variant before timing")
    ap.add_argument("--iters", type=int, default=3000, help="timed calls per variant")
    ap.add_argument("--out", default="results/preprocess/variants.json")
    ap.add_argument("--expect-clocks", choices=["on", "off", "any"], default="on",
                    help="jetson_clocks state asserted at start and end (inferred from sysfs, as bench/run.py)")
    args = ap.parse_args()

    snap0 = check_clocks(args.expect_clocks, "start")
    input_hw = tuple(int(v) for v in args.input_hw.split("x"))
    imgs, _ = load_images(args.images, args.limit, input_hw)
    pipe = Pipeline(args.engine, input_hw, threshold=0.5, num_select=300)
    V = Variants(pipe)
    names = ["current", "float_resize", "uint8_resize"]
    ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    def call(name: str, img: np.ndarray) -> float:
        h, w, _ = img.shape
        pipe.h_stage_np[: h * w * 3] = img.reshape(-1)
        with torch.cuda.stream(pipe.stream):
            ev0.record()
            getattr(V, name)(h, w)
            ev1.record()
        ev1.synchronize()
        return ev0.elapsed_time(ev1)

    # numerics vs current, on every input image
    maxdiff = {n: 0.0 for n in names}
    for img in imgs:
        call("current", img)
        ref = pipe.d_in[0].clone()
        for n in names:
            call(n, img)
            maxdiff[n] = max(maxdiff[n], float((pipe.d_in[0] - ref).abs().max()))

    kernels: dict = {}
    try:
        from torch.profiler import ProfilerActivity, profile
        for n in names:
            for img in imgs[:4]:
                call(n, img)
            reps = 20
            with profile(activities=[ProfilerActivity.CUDA]) as prof:
                for i in range(reps):
                    call(n, imgs[i % len(imgs)])
            ev = [e for e in prof.events() if e.device_type.name == "CUDA"]
            kn = [e.name for e in ev if not e.name.startswith(("Memcpy", "Memset"))]
            mc = [e.name for e in ev if e.name.startswith(("Memcpy", "Memset"))]
            kernels[n] = {"kernels_per_call": len(kn) / reps, "memcpy_per_call": len(mc) / reps,
                          "kernel_names": sorted(set(kn)), "memcpy_names": sorted(set(mc)),
                          # profiled run (per-op serialisation): op durations, for the H2D share only
                          "h2d_us_per_call": sum(e.time_range.elapsed_us() for e in ev
                                                 if e.name.startswith("Memcpy HtoD")) / reps,
                          "kernels_us_per_call": sum(e.time_range.elapsed_us() for e in ev
                                                     if not e.name.startswith(("Memcpy", "Memset"))) / reps}
    except Exception as e:  # noqa: BLE001 - CUPTI may be unavailable in the container
        kernels = {"error": f"{type(e).__name__}: {e}"}

    clk0 = clocks_state()
    for i in range(args.warmup):
        for n in names:
            call(n, imgs[i % len(imgs)])
    t0 = time.time()
    times = {n: [] for n in names}
    for i in range(args.iters):
        for n in (names if i % 2 == 0 else names[::-1]):  # interleaved, alternating order
            times[n].append(call(n, imgs[i % len(imgs)]))
    t1 = time.time()
    snap1 = check_clocks(args.expect_clocks, "end")

    out = {
        "what": "GPU preprocessing stage (same span as worker_e2e 'pre'): H2D uint8 copy -> engine input filled",
        "variants": {
            "current": "H2D; uint8->float32 /255 at input resolution; resize 384 bilinear no antialias; "
                       "(x-mean)/std; copy into engine input (= main matrix)",
            "float_resize": "H2D; uint8->float32 at input resolution; resize 384; fused affine into engine input "
                            "(mathematically identical to current)",
            "uint8_resize": "H2D; resize 384 on uint8 (rounded to uint8); uint8->float32 at 384x384; fused affine "
                            "into engine input (not identical: rounding)",
        },
        "input_hw": list(input_hw), "n_images": len(imgs), "iters_per_variant": args.iters,
        "warmup_per_variant": args.warmup, "duration_s": round(t1 - t0, 1),
        "latency_ms": {n: summarize_ms(times[n]) for n in names},
        "max_abs_diff_vs_current": maxdiff,
        "cuda_ops": kernels,
        "clocks_start": clk0, "clocks_end": clocks_state(),
        "expect_clocks": args.expect_clocks,
        "jetson_clocks_inferred_active_start_end": [snap0["jetson_clocks"]["inferred_active"],
                                                    snap1["jetson_clocks"]["inferred_active"]],
        "clocks_snapshot_start": snap0, "clocks_snapshot_end": snap1,
        "container": container_metadata(),
        "engine": args.engine,
    }
    p50 = {n: out["latency_ms"][n]["p50"] for n in names}
    out["p50_ratio_vs_current"] = {n: p50[n] / p50["current"] for n in names}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({"p50": p50, "maxdiff": maxdiff,
                      "kernels": {k: v.get("kernels_per_call") for k, v in kernels.items()
                                  if isinstance(v, dict)}}, indent=1))


if __name__ == "__main__":
    main()
