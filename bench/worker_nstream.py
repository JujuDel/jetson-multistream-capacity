"""N cameras at 15 fps through one pipeline (runs in the container, launched by bench/run.py --kind nstream).

Sources of frames (--source):
  gen      a separate generator process (bench/loadgen.py) sends descriptors through a kernel pipe. The pipe IS the
           queue: 1 MiB = 32,768 frames, FIFO, nothing is ever dropped; a full pipe makes the run invalid
  virtual  same schedule, read directly by the pipeline thread: no generator, no pipe (their cost = gen - virtual)
  closed   next frame as soon as the previous one is done, as in v1 (N = 1 only, no schedule, no verdict)
Modes (--mode):
  serial   one thread, one frame in flight: the v1 pipeline with another source
  overlap  T1 copies and launches, T2 waits for the GPU and post-processes; --slots frames in flight
  null     descriptors are read and discarded: the generator alone
Latency starts at the DUE time of the frame, not at its emission or hand-over. Pixels are already in the memory of this
process; the copy to pinned memory is timed as in v1.
"""

from __future__ import annotations

import argparse
import collections
import csv
import gc
import gzip
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from bench.arrivals import DESC, NS, frames_per_camera, phases_ns, schedule  # noqa: E402
from bench.nstream_stats import COLS, analyze, generator_report  # noqa: E402

PIPE_BYTES = 1 << 20
F_SETPIPE_SZ = 1031
DRAIN_S = 1.0
now, cpu = time.monotonic_ns, time.thread_time_ns


# --- sources: next() -> (cam, img, k, due_ns, emit_ns) or None at the end ---------------------------------------------
class GenSource:
    def __init__(self, a: argparse.Namespace, n_images: int):
        import fcntl

        self.rfd, wfd = os.pipe()
        self.capacity = fcntl.fcntl(wfd, F_SETPIPE_SZ, PIPE_BYTES) // DESC.size
        self.proc = subprocess.Popen(
            [sys.executable, str(REPO / "bench/loadgen.py"), "--fd", str(wfd), "--n", str(a.n), "--phases", a.phases,
             "--seed", str(a.rep), "--total-s", str(a.warmup_s + a.duration_s + DRAIN_S), "--n-images", str(n_images),
             "--core", str(a.gen_core)], pass_fds=(wfd,), stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        os.close(wfd)  # the generator holds the only write end: its exit is our end of file
        if self.proc.stdout.readline().strip() != "ready":
            raise RuntimeError("the generator did not start")

    def start(self) -> int:
        t0 = now() + NS // 2
        self.proc.stdin.write(f"{t0}\n")
        self.proc.stdin.flush()
        return t0

    def next(self):
        b = os.read(self.rfd, DESC.size)
        if not b:
            return None
        cam, img, k, due, emit, _ = DESC.unpack(b)
        return cam, img, k, due, emit

    def finish(self) -> dict:
        os.close(self.rfd)
        out, _ = self.proc.communicate(timeout=10)
        return {**json.loads(out.strip().splitlines()[-1]), "pipe_capacity_frames": self.capacity}


class VirtualSource:
    def __init__(self, a: argparse.Namespace, n_images: int):
        self.n_images = n_images
        self.frames = schedule(phases_ns(a.n, a.phases, a.rep), a.warmup_s + a.duration_s + DRAIN_S)

    def start(self) -> int:
        self.t0, self.it = now() + NS // 2, iter(self.frames)
        return self.t0

    def next(self):
        f = next(self.it, None)
        if f is None:
            return None
        due = self.t0 + f.due
        while (dt := due - now()) > 0:
            time.sleep(dt / NS)
        return f.cam, (f.cam + f.k) % self.n_images, f.k, due, due

    def finish(self) -> dict:
        return {"status": "ok", "n_scheduled": len(self.frames), "n_emitted": len(self.frames)}


class ClosedSource:
    """v1 window: from the first frame after the warmup to the end of the last frame started within duration_s."""

    def __init__(self, a: argparse.Namespace, n_images: int):
        self.n_images, self.k = n_images, 0
        self.warmup, self.duration = round(a.warmup_s * NS), round(a.duration_s * NS)
        self.window: list[int] = []

    def start(self) -> int:
        self.t0 = now()
        return self.t0

    def next(self):
        t = now()
        if not self.window and t >= self.t0 + self.warmup:
            self.window = [t]
        if self.window and t >= self.window[0] + self.duration:
            self.window.append(t)
            return None
        self.k += 1
        return 0, (self.k - 1) % self.n_images, self.k - 1, t, t

    def finish(self) -> dict:
        return {"status": "ok", "n_scheduled": self.k, "n_emitted": self.k}


# --- processing -------------------------------------------------------------------------------------------------------
class FakePipeline:
    """Sleeps instead of computing, with one GPU timeline shared by the slots. For the tests: no torch, no GPU."""

    def __init__(self, n_slots: int, copy_ms: float, gpu_ms: float, post_ms: float):
        self.copy_ms, self.gpu_ms, self.post_ms = copy_ms, gpu_ms, post_ms
        self.slots = [argparse.Namespace(img=0, end=0) for _ in range(n_slots)]
        self.gpu_free = 0

    def copy(self, s, img_idx: int) -> None:
        s.img = img_idx
        time.sleep(self.copy_ms / 1e3)

    def launch(self, s) -> None:
        s.end = self.gpu_free = max(now(), self.gpu_free) + int(self.gpu_ms * 1e6)

    def wait(self, s) -> None:
        time.sleep(max(0, s.end - now()) / NS)

    def post(self, s) -> dict:
        time.sleep(self.post_ms / 1e3)
        return {"img": s.img}

    def gpu_times(self, s) -> tuple[float, float, float, float]:
        return 0.0, self.gpu_ms, 0.0, 0.0

    @staticmethod
    def digest(dets: dict) -> tuple[int, int]:
        return dets["img"], dets["img"]


class Runner:
    """Moves frames from the source through the pipeline; `rows` gets one record per frame received."""

    def __init__(self, pipe, src, deadline_ns: int | None, pause: tuple[int, int] | None):
        self.pipe, self.src, self.deadline, self.pause = pipe, src, deadline_ns, pause
        self.rows: list[dict] = []
        self.pause_done: tuple[int, int] | None = None
        self.rss_at: list[int] = []  # when to read the memory of the process (start and end of the window)
        self.rss_mb: list[float] = []
        self.policies_at: int | None = None  # when to read the scheduling policy of the threads (once, in the warmup)
        self.policies: dict[str, int] = {}

    def take(self) -> dict | None:
        """Next frame to process. Frames taken after the deadline are recorded as not processed."""
        while (d := self.src.next()) is not None:
            t = now()
            r = dict.fromkeys(COLS)
            r["cam"], r["img"], r["k"], r["due_ns"], r["emit_ns"] = d
            self.rows.append(r)
            if self.rss_at and t >= self.rss_at[0]:
                self.rss_at.pop(0)
                self.rss_mb.append(rss_mb())
            if self.policies_at is not None and t >= self.policies_at:
                self.policies_at, self.policies = None, thread_policies()
            if self.deadline is not None and t >= self.deadline:
                continue
            r["take_ns"] = t
            if self.pause and not self.pause_done and t >= self.pause[0]:  # injected fault (tests)
                time.sleep(self.pause[1] / NS)
                self.pause_done = (t, now())
            return r
        return None

    def submit(self, s, r: dict) -> None:
        c = cpu()
        self.pipe.copy(s, r["img"])
        r["copied_ns"] = now()
        self.pipe.launch(s)
        r["launched_ns"] = now()
        r["cpu_submit_ns"] = cpu() - c

    def complete(self, s, r: dict) -> None:
        c0 = cpu()
        self.pipe.wait(s)
        r["synced_ns"] = now()
        c1 = cpu()
        dets = self.pipe.post(s)
        r["done_ns"] = now()
        r["cpu_wait_ns"], r["cpu_post_ns"] = c1 - c0, cpu() - c1
        r["pre_ms"], r["infer_ms"], r["d2h_ms"], r["gpu_gap_ms"] = self.pipe.gpu_times(s)
        r["n_dets"], r["crc"] = self.pipe.digest(dets)

    def serial(self) -> None:
        s = self.pipe.slots[0]
        while (r := self.take()) is not None:
            self.submit(s, r)
            self.complete(s, r)

    def null(self) -> None:
        while self.take() is not None:
            pass

    def overlap(self) -> None:
        free, launched, err = queue.SimpleQueue(), queue.SimpleQueue(), []
        for s in self.pipe.slots:
            free.put(s)

        def t2() -> None:
            try:
                while (x := launched.get()) is not None:
                    self.complete(*x)
                    free.put(x[0])
            except BaseException as e:  # noqa: BLE001  (re-raised in the main thread)
                err.append(e)
                free.put(None)

        th = threading.Thread(target=t2, name="post")
        th.start()
        try:
            # slot first, frame second: a frame waits in the pipe, not in this thread
            while (s := free.get()) is not None and (r := self.take()) is not None:
                self.submit(s, r)
                launched.put((s, r))
        finally:
            launched.put(None)
            th.join()
        if err:
            raise err[0]


def rss_mb() -> float:
    """Resident memory of this process (/proc/self/statm). GPU buffers are not in it: see RAM in the tegrastats log."""
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20


def thread_policies() -> dict[str, int]:
    """Number of threads of this process per scheduling policy (/proc, field 41). Only the generator may be in real time."""
    names = {0: "normal", 1: "fifo", 2: "round_robin", 3: "batch", 5: "idle", 6: "deadline"}
    out: collections.Counter = collections.Counter()
    for p in Path("/proc/self/task").iterdir():
        try:
            s = (p / "stat").read_text()
        except OSError:  # the thread has just ended
            continue
        out[names[int(s[s.rindex(")") + 2:].split()[38])]] += 1
    return dict(out)


def prewarm(run: Runner, n: int) -> None:
    """First calls allocate memory and must not create a queue at T0. Not recorded."""
    for i in range(n):
        s = run.pipe.slots[i % len(run.pipe.slots)]
        r = dict.fromkeys(COLS, 0)
        run.submit(s, r)
        run.complete(s, r)


def write_frames(path: Path, rows: list[dict], t0: int) -> None:
    """Every frame received. Stamps are in microseconds from T0, CPU times in microseconds."""

    def cell(c: str, v):
        if v is None:
            return ""
        if c.endswith("_ns"):
            return f"{(v - (0 if c.startswith('cpu') else t0)) / 1e3:.1f}"
        return f"{v:.4f}" if isinstance(v, float) else v

    with gzip.open(path, "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow([c.replace("_ns", "_us") for c in COLS])
        w.writerows([cell(c, r[c]) for c in COLS] for r in rows)


def check_detections(rows: list[dict], ref: dict) -> dict:
    """Every processed frame against the reference digest of its image: v1, or one image in flight with the same --pre."""
    want = [(i["n_dets"], i["crc32"]) for i in ref["images"]]
    done = [r for r in rows if r["done_ns"] is not None]
    bad = [r for r in done if (r["n_dets"], r["crc"]) != want[r["img"]]]
    return {"n_checked": len(done), "n_different": len(bad), "images_seen": len({r["img"] for r in done}),
            "examples": [{k: r[k] for k in ("cam", "k", "img", "n_dets")} for r in bad[:5]]}


def run(a: argparse.Namespace) -> dict:
    cores = sorted(os.sched_getaffinity(0) - {a.gen_core})
    os.sched_setaffinity(0, cores)  # before torch and CUDA start their threads, which inherit it
    if a.source == "closed" and (a.n != 1 or a.mode != "serial"):
        raise SystemExit("--source closed is the v1 regime: --n 1 --mode serial only")
    ref = json.loads(Path(a.ref).read_text()) if a.ref else None
    if ref and ref.get("pre", "v1") != a.pre:
        raise SystemExit(f"--ref {a.ref} was computed with --pre {ref.get('pre', 'v1')}, not {a.pre}")
    if a.mode == "null" and a.source != "gen":
        raise SystemExit("--mode null measures the generator: --source gen only")
    per_cam = frames_per_camera(a.duration_s)
    frames_per_camera(a.warmup_s)
    n_slots = a.slots if a.mode == "overlap" else 1
    meta: dict = {}
    if a.mode == "null":
        pipe, n_images = None, 16
    elif a.fake_ms:
        pipe, n_images = FakePipeline(n_slots, *a.fake_ms), 16
    else:
        import torch

        from bench.slot_pipeline import SlotPipeline
        from bench.sysinfo import container_metadata
        from bench.worker_e2e import load_images

        imgs, _ = load_images(a.images, a.limit, tuple(int(v) for v in a.input_hw.split("x")))
        pipe, n_images = SlotPipeline(a.engine, imgs, n_slots, a.threshold, a.num_select, a.pre), len(imgs)
        meta = {"container": container_metadata(), "engine_io_dtypes": pipe.io_dtypes,
                "torch_num_threads": torch.get_num_threads(),
                "inputs": {"glob": a.images, "n_images": n_images, "resized_to": a.input_hw}}

    src = {"gen": GenSource, "virtual": VirtualSource, "closed": ClosedSource}[a.source](a, n_images)
    r = Runner(pipe, src, None, None)
    graph = None
    if pipe:
        prewarm(r, a.prewarm)
        if a.cuda_graph:
            graph = pipe.capture_graph()  # after the prewarm: TensorRT must have run once, and no frame is in flight
            prewarm(r, a.prewarm)
    gc.collect()  # no collector pause during the run, as in the generator (protocol, A10)
    gc.freeze()
    gc.disable()
    unix_minus_mono = time.time_ns() - now()
    t0 = src.start()
    w0 = t0 + round(a.warmup_s * NS)
    w1 = w0 + round(a.duration_s * NS)
    open_loop = a.source != "closed"
    r.deadline = w1 + round(DRAIN_S * NS) if open_loop else None
    if a.inject_pause_ms:
        r.pause = (w0 + round(a.inject_at_s * NS), round(a.inject_pause_ms * 1e6))
    r.rss_at, r.policies_at = [w0, w1], (t0 + w0) // 2
    {"serial": r.serial, "overlap": r.overlap, "null": r.null}[a.mode]()
    r.rss_mb += [rss_mb() for _ in r.rss_at]  # closed loop: no frame is taken after the window
    gc_off = not gc.isenabled()
    gc.unfreeze()
    gc.enable()
    if not open_loop:
        w0, w1 = src.window
    gen = src.finish()

    out = {
        "kind": "nstream",
        "definition": __doc__.split("\n\n")[0] + " Latency from the due time to detections in host memory.",
        "engine": a.engine, "n_cameras": a.n, "mode": a.mode, "source": a.source, "n_slots": n_slots,
        "pre": a.pre, "cuda_graph": graph, "phases": a.phases if open_loop else None,
        "phase_seed": a.rep if open_loop and a.phases == "random" else None,
        "phases_ms": [p / 1e6 for p in phases_ns(a.n, a.phases, a.rep)] if open_loop else None,
        "warmup_s": a.warmup_s, "drain_s": DRAIN_S if open_loop else None, "prewarm_frames": a.prewarm,
        "threshold": a.threshold, "num_select": a.num_select, **meta,
        "cores": {"generator": a.gen_core if a.source == "gen" else None, "pipeline": cores},
        "window_start_unix": (w0 + unix_minus_mono) / 1e9, "window_end_unix": (w1 + unix_minus_mono) / 1e9,
        "window_s": (w1 - w0) / 1e9, "generator": gen, "gc_disabled": gc_off,
        "pipeline_threads_by_policy": r.policies,
        "process_rss_mb": {"window_start": r.rss_mb[0], "window_end": r.rss_mb[1], "growth": r.rss_mb[1] - r.rss_mb[0]},
        "fake_pipeline_ms": a.fake_ms, "injected_pause_ms": a.inject_pause_ms or None,
    }
    valid = {"all_frames_emitted": gen["status"] == "ok" and gen["n_emitted"] == gen["n_scheduled"],
             "all_frames_received": len(r.rows) == gen["n_emitted"], "no_fault_injected": not a.inject_pause_ms,
             "real_pipeline": not a.fake_ms, "gc_disabled_all_along": gc_off,
             "pipeline_normal_priority": set(r.policies) == {"normal"}}
    if a.source == "gen":
        out["generator"] |= generator_report(r.rows, w0, w1)
        valid["generator_on_time"], valid["generator_real_time"] = out["generator"]["ok"], gen.get("real_time", False)
    if a.mode == "null":
        out["n_images"] = len(r.rows)
    else:
        out |= analyze(r.rows, a.n, w0, w1, r.deadline if open_loop else w1, per_cam if open_loop else None)
        valid["stamps_in_order"] = out["stamps_in_order"]
        if open_loop:
            valid["each_camera_has_all_its_frames"] = out["each_camera_has_all_its_frames"]
        if ref:
            out["detections"] = check_detections(r.rows, ref) | {"reference": a.ref}
            valid["detections_equal_reference"] = out["detections"]["n_different"] == 0
        elif not a.fake_ms:
            valid["detections_equal_reference"] = False  # a real run without reference is not a result
        out["throughput_img_s"] = out["n_images"] / out["window_s"]
    if r.pause_done:
        out["injected_pause"] = {"start_s": (r.pause_done[0] - w0) / 1e9, "end_s": (r.pause_done[1] - w0) / 1e9}
    out["valid"] = {**valid, "ok": all(valid.values())}
    write_frames(Path(a.out + ".frames.csv.gz"), r.rows, t0)
    return out


def headline(o: dict) -> str:
    s = f"N={o['n_cameras']} {o['mode']}/{o['source']}"
    if "cameras" in o:
        lost = sum(c["n_due"] - c["n_processed"] for c in o["cameras"])
        p = f"infinite, {lost} frames unprocessed" if o["worst_p99_ms"] is None else f"{o['worst_p99_ms']:.2f} ms"
        s += f" served={o['served']} worst p99={p} (camera {o['worst_camera']})"
    elif "processed_frames_ms" in o:
        t = o["processed_frames_ms"]["total"]
        s += f" p50={t['p50']:.3f} p99={t['p99']:.3f} ms"
    if "utilization" in o:
        s += f" stream occupied {o['utilization']['stream_occupied_pct']:.0f} %"
    return s + f" valid={o['valid']['ok']}" + ("" if o["valid"]["ok"] else f" {[k for k, v in o['valid'].items() if not v]}")


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", default=None)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--mode", choices=["serial", "overlap", "null"], required=True)
    ap.add_argument("--source", choices=["gen", "virtual", "closed"], default="gen")
    ap.add_argument("--phases", choices=["sync", "random"], default="sync")
    ap.add_argument("--rep", type=int, default=0, help="repetition number = seed of the random phases")
    ap.add_argument("--slots", type=int, default=2, help="frames in flight in overlap mode")
    ap.add_argument("--pre", choices=["v1", "float_resize"], default="v1", help="GPU preprocessing (bench/slot_pipeline.py)")
    ap.add_argument("--cuda-graph", action="store_true", help="replay the inference as one CUDA graph")
    ap.add_argument("--gen-core", type=int, default=5, help="core of the generator, removed from the pipeline")
    ap.add_argument("--images", default="data/coco/val2017_dl/val2017/*.jpg")
    ap.add_argument("--limit", type=int, default=16)
    ap.add_argument("--input-hw", default="1080x1920")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--num-select", type=int, default=300)
    ap.add_argument("--ref", default=None, help="reference digests (bench/detections_ref.py)")
    ap.add_argument("--prewarm", type=int, default=100)
    ap.add_argument("--warmup-s", type=float, default=10)
    ap.add_argument("--duration-s", type=float, default=60)
    ap.add_argument("--out", required=True, help="output prefix (writes <out>.json and <out>.frames.csv.gz)")
    ap.add_argument("--inject-pause-ms", type=float, default=0, help="test: stop the pipeline thread once")
    ap.add_argument("--inject-at-s", type=float, default=1)
    ap.add_argument("--fake-ms", type=lambda s: [float(v) for v in s.split(",")], default=None,
                    help="test: copy,gpu,post durations of a pipeline that only sleeps")
    return ap


def main() -> None:
    a = parser().parse_args()
    out = run(a)
    Path(a.out + ".json").write_text(json.dumps(out, indent=2, allow_nan=False))
    print(headline(out))


if __name__ == "__main__":
    main()
