"""Hardware decoding next to the pipeline: N H.265 1080p streams at 15 fps through NVDEC, frames thrown away (host process).

The decoder is NOT connected to the pipeline: no NV12 to RGB conversion, no transfer to the GPU, nothing is kept.
Live sources: frame k of every stream is due at T0 + k / 15 s on an absolute schedule and is given to the decoder at that time,
whatever the decoder does. A decoder that is too slow therefore shows as a growing queue. All the streams are in phase.
Started by bench/run.py --decode-streams N (it prints "ready", decodes until SIGTERM, then writes <out>.decode.{json,csv.gz}).
Its threads have the normal priority and the cores of the pipeline: a real system decodes on them too.

  python3 bench/decode_load.py --max-speed --streams 8 --out <prefix>    decoder alone, no schedule: its capacity

Decoder load: tegrastats and nvidia-smi do not report NVDEC with this driver (L4T R39.2, 595). What is recorded instead:
the frames out of each stream, the time NVDEC was powered on (runtime_active_time, sysfs), and the capacity above.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import gzip
import json
import os
import signal
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from bench.nstream_stats import MAX_BACKLOG_GROWTH, camera_report, pct_inf  # noqa: E402
from bench.tegrastats import TegraStats  # noqa: E402

NVDEC = Path("/sys/class/devfreq/15480000.nvdec")
CLIP = Path("results/v2/decode/clip.json")
NS, PR_SET_PDEATHSIG = 1_000_000_000, 1
DRAIN_S = 1.0


def nvdec_state() -> dict:
    """Powered-on time since boot (ms) and clock. The counter stands still when nobody decodes. It is not a load: NVDEC stays
    on for a short delay after each burst."""
    return {"active_ms": int((NVDEC / "device/power/runtime_active_time").read_text()), "hz": int((NVDEC / "cur_freq").read_text())}


def report(prefix: Path, win_unix: tuple[float, float]) -> dict:
    """Did the decoder keep up in the measurement window of the pipeline? Same criteria 2 and 3 as a camera (protocol, section 2)."""
    d = json.loads(prefix.with_name(prefix.name + ".decode.json").read_text())
    w0, w1 = (round((t - d["unix_minus_mono"]) * NS) for t in win_unix)
    with gzip.open(prefix.with_name(prefix.name + ".decode.csv.gz"), "rt") as f:
        rows = [{"cam": int(r["stream"]), "due_ns": d["t0_ns"] + int(r["due_us"]) * 1000,
                 **{f"{k}_ns": d["t0_ns"] + int(r[f"{k}_us"]) * 1000 if r[f"{k}_us"] else None for k in ("fed", "done")}} for r in csv.DictReader(f)]
    cams = [camera_report(c, [r for r in rows if r["cam"] == c], w0, w1, w1 + round(DRAIN_S * NS)) for c in range(d["streams"])]
    s = [x for x in d["nvdec_samples"] if w0 - NS <= x["t_ns"] <= w1 + 2 * NS]  # one per second
    on = [(b["active_ms"] - a["active_ms"]) * 1e6 / (b["t_ns"] - a["t_ns"]) for a, b in zip(s, s[1:])]
    late = sorted((r["fed_ns"] - r["due_ns"]) / 1e6 for r in rows if w0 <= r["due_ns"] < w1 and r["fed_ns"])
    checks = {"all_streams_999_per_1000_decoded": all(c["n_due"] and c["criteria"]["processed_999_per_1000"] for c in cams),
              f"no_queue_growth_above_{MAX_BACKLOG_GROWTH}": all(c["criteria"]["backlog_not_growing"] for c in cams),
              "nvdec_used_every_second": bool(on) and s[0]["t_ns"] <= w0 and s[-1]["t_ns"] >= w1 and min(on) > 0, "no_decoder_error": not d["errors"]}
    return {k: d[k] for k in ("streams", "fps", "clip", "clip_sha256", "kbps_per_stream", "cores", "nice", "errors")} | {
        "frames_due_per_stream": [c["n_due"] for c in cams], "frames_decoded_per_stream": [c["n_processed"] for c in cams],
        "worst_decode_p99_ms": max((c["p99_ms"] if c["p99_ms"] is not None else 1e9) for c in cams), "worst_decode_max_ms": max((c["max_ms"] if c["max_ms"] is not None else 1e9) for c in cams),
        "fed_late_p99_ms": pct_inf(late, 99) if late else None, "fed_late_max_ms": late[-1] if late else None, "nvdec_on_pct": round(100 * sum(on) / len(on), 1) if on else 0.0,
        "nvdec_mhz": sorted({x["hz"] // 1_000_000 for x in s}), "cpu_pct_of_one_core": d["cpu_pct_of_one_core"], "checks": checks, "ok": all(checks.values())}


class Streams:
    def __init__(self, n: int, rec: dict, live: bool):
        import gi

        gi.require_version("Gst", "1.0")
        from gi.repository import Gst

        Gst.init(None)
        self.Gst, self.n, self.fps, self.gop = Gst, n, rec["fps"], rec["gop_frames"]
        data, at, self.aus = (REPO / rec["clip"]).read_bytes(), 0, []
        for size in rec["frame_bytes"]:
            self.aus.append(data[at:at + size])
            at += size
        self.done: list[dict[int, int]] = [{} for _ in range(n)]
        self.pipes, self.srcs = [], []
        for c in range(n):
            p = Gst.parse_launch(
                f"appsrc name=src format=time is-live={str(live).lower()} block={str(not live).lower()} max-buffers={0 if live else 8} max-bytes=0 max-time=0 "
                f"caps=video/x-h265,stream-format=byte-stream,alignment=au,width={rec['width']},height={rec['height']},framerate={self.fps}/1 ! "
                "h265parse ! nvv4l2decoder ! video/x-raw(memory:NVMM) ! fakesink name=sink sync=false signal-handoffs=true")
            p.get_by_name("sink").connect("handoff", self.out, c)
            self.pipes.append(p)
            self.srcs.append(p.get_by_name("src"))
            p.set_state(Gst.State.PLAYING)

    def out(self, _sink, buf, _pad, c: int) -> None:
        self.done[c][round(buf.pts * self.fps / NS)] = time.monotonic_ns()

    def feed(self, c: int, k: int) -> None:
        """Stream c starts at image c: the streams show different images at the same time, and their IDR frames coincide."""
        b = self.Gst.Buffer.new_wrapped(self.aus[(k + c * self.gop) % len(self.aus)])
        b.pts, b.duration = k * NS // self.fps, NS // self.fps
        self.srcs[c].emit("push-buffer", b)

    def errors(self) -> list[str]:
        out = []
        for c, p in enumerate(self.pipes):
            while m := p.get_bus().pop_filtered(self.Gst.MessageType.ERROR | self.Gst.MessageType.WARNING):
                out.append(f"stream {c}: {(m.parse_error() if m.type == self.Gst.MessageType.ERROR else m.parse_warning())[0].message}")
        return out

    def close(self) -> None:
        for p in self.pipes:
            p.set_state(self.Gst.State.NULL)


def live(st: Streams, a: argparse.Namespace, base: dict, stop: threading.Event) -> None:
    fed: list[list[int]] = [[] for _ in range(st.n)]
    samples, ready, k = [], False, 0
    t0, cpu0 = time.monotonic_ns() + NS // 5, time.process_time()
    while not stop.is_set():
        due = t0 + k * NS // st.fps
        if (d := due - time.monotonic_ns()) > 0:
            time.sleep(d / NS)
        for c in range(st.n):
            st.feed(c, k)
            fed[c].append(time.monotonic_ns())
        if k % st.fps == 0:
            samples.append({"t_ns": time.monotonic_ns(), **nvdec_state()})
        k += 1
        if not ready and all(len(x) >= 2 * st.fps for x in st.done):
            ready = True
            print("ready", flush=True)
        elif not ready and k > 20 * st.fps:
            raise SystemExit(f"no output after 20 s: {[len(x) for x in st.done]} frames, {st.errors()}")
    wall = (time.monotonic_ns() - t0) / NS
    cpu = 100 * (time.process_time() - cpu0) / wall
    time.sleep(DRAIN_S)
    samples.append({"t_ns": time.monotonic_ns(), **nvdec_state()})
    errors = st.errors()
    st.close()
    us = lambda t: "" if t is None else (t - t0) // 1000  # noqa: E731
    with gzip.open(f"{a.out}.decode.csv.gz", "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stream", "k", "due_us", "fed_us", "done_us"])
        w.writerows([c, i, us(t0 + i * NS // st.fps), us(t), us(st.done[c].get(i))] for c in range(st.n) for i, t in enumerate(fed[c]))
    Path(f"{a.out}.decode.json").write_text(json.dumps(base | {
        "t0_ns": t0, "unix_minus_mono": time.time() - time.monotonic(), "frames_fed": k, "cpu_pct_of_one_core": round(cpu, 1), "errors": errors, "nvdec_samples": samples}, indent=1))


def max_speed(st: Streams, a: argparse.Namespace, base: dict) -> None:
    """Every stream fed as fast as the decoder accepts. Frames out between 2 s and 2 s + --seconds."""
    stop = threading.Event()

    def feeder(c: int) -> None:
        k = 0
        while not stop.is_set():
            st.feed(c, k)
            k += 1

    for c in range(st.n):
        threading.Thread(target=feeder, args=(c,), daemon=True).start()
    time.sleep(2)
    ts = TegraStats(100, raw_log=None).start()
    n0, t0, a0 = sum(map(len, st.done)), time.monotonic_ns(), nvdec_state()
    time.sleep(a.seconds)
    n1, t1, a1 = sum(map(len, st.done)), time.monotonic_ns(), nvdec_state()
    stop.set()
    gr3d = [x["gr3d_pct"] for x in ts.stop() if "gr3d_pct" in x]
    rate, need = (n1 - n0) / (t1 - t0) * NS, st.n * st.fps
    out = base | {"mode": "max_speed", "seconds": round((t1 - t0) / NS, 2), "frames": n1 - n0, "decoded_fps": round(rate, 1), "nvdec_mhz": a1["hz"] // 1_000_000,
                  "nvdec_on_pct": round(100 * (a1["active_ms"] - a0["active_ms"]) * 1e6 / (t1 - t0), 1), "fps_needed": need, "deduced_load_pct": round(100 * need / rate, 1), "gr3d_pct_mean": round(sum(gr3d) / len(gr3d), 1), "gr3d_pct_max": max(gr3d), "errors": st.errors()}
    Path(f"{a.out}.json").write_text(json.dumps(out, indent=1))
    print(f"decoder alone: {rate:.0f} frames/s with {st.n} streams; {need} needed, load {100 * need / rate:.0f} % (deduced)", flush=True)
    os._exit(0 if not out["errors"] else 1)  # the feeders are blocked in appsrc: no clean stop is needed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--streams", type=int, required=True)
    ap.add_argument("--out", required=True, help="prefix of the files written")
    ap.add_argument("--gen-core", type=int, default=5, help="core of the load generator, left to it")
    ap.add_argument("--max-speed", action="store_true")
    ap.add_argument("--seconds", type=float, default=15)
    a = ap.parse_args()
    ctypes.CDLL(None).prctl(PR_SET_PDEATHSIG, signal.SIGTERM, 0, 0, 0)  # never outlive bench/run.py
    cores = sorted(os.sched_getaffinity(0) - {a.gen_core})
    os.sched_setaffinity(0, cores)
    stop = threading.Event()
    for s in (signal.SIGTERM, signal.SIGINT):
        signal.signal(s, lambda *_: stop.set())
    rec = json.loads((REPO / CLIP).read_text())
    st = Streams(a.streams, rec, not a.max_speed)
    base = {"streams": a.streams, "fps": rec["fps"], "clip": str(CLIP), "clip_sha256": rec["sha256"], "kbps_per_stream": rec["kbps_measured"], "cores": cores, "nice": os.nice(0)}
    max_speed(st, a, base) if a.max_speed else live(st, a, base, stop)


if __name__ == "__main__":
    main()
