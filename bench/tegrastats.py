"""tegrastats sampler and power/energy accounting, stdlib only (runs on the host).

Each tegrastats line is time-stamped on ARRIVAL with time.time() (CLOCK_REALTIME, shared with the containers, which
use no time namespace). tegrastats writes line-buffered to a pipe (checked: ~105 ms period at --interval 100), so
the arrival stamp lags the sensor read by well under one period. The GPU and EMC devfreq cur_freq are read from
sysfs on the same tick (tegrastats on this board does not print EMC_FREQ without root, nor GR3D frequency).

Orin Nano rails exposed by tegrastats: VDD_IN (total module input), VDD_CPU_GPU_CV (CPU + GPU + CV cluster, one
rail: the board has no separate GPU rail), VDD_SOC. Each line's first number is the instantaneous value (mW).

Energy over a window [a, b]: trapezoidal integral of the samples restricted to [a, b], with linear interpolation at
the edges. Assumption (not measured): the INA3221 reading is representative of the ~100 ms between two samples.
"""

from __future__ import annotations

import csv
import gzip
import re
import subprocess
import threading
import time
from pathlib import Path

from bench.sysinfo import EMC_DEVFREQ, GPU_DEVFREQ, _int

RAIL_RE = re.compile(r"\b(VDD_[A-Z0-9_]+|VIN_[A-Z0-9_]+) (\d+)mW/(\d+)mW(?:/(\d+)mW)?")
TEMP_RE = re.compile(r"\b(\w+)@(-?[\d.]+)C/")
GR3D_RE = re.compile(r"GR3D_FREQ (\d+)%")
RAM_RE = re.compile(r"RAM (\d+)/(\d+)MB")
CPU_RE = re.compile(r"CPU \[([^\]]*)\]")
OC_RE = re.compile(r"\b(oc\d_event_cnt) (\d+)")

FIELDS = ["t", "VDD_IN_mW", "VDD_CPU_GPU_CV_mW", "VDD_SOC_mW", "gr3d_pct", "gpu_hz", "emc_hz", "ram_used_mb",
          "cpu_load_mean_pct", "tj_C", "gpu_C", "cpu_C", "soc0_C", "soc1_C", "soc2_C",
          "oc1_event_cnt", "oc2_event_cnt", "oc3_event_cnt"]


def parse_line(line: str) -> dict:
    d: dict = {}
    for name, cur, *_ in RAIL_RE.findall(line):
        d[f"{name}_mW"] = int(cur)
    for name, val in TEMP_RE.findall(line):
        d[f"{name}_C"] = float(val)
    if m := GR3D_RE.search(line):
        d["gr3d_pct"] = int(m.group(1))
    if m := RAM_RE.search(line):
        d["ram_used_mb"] = int(m.group(1))
    if m := CPU_RE.search(line):
        loads = [int(x.split("%")[0]) for x in m.group(1).split(",") if "%" in x]
        d["cpu_load_mean_pct"] = round(sum(loads) / len(loads), 2) if loads else None
        d["cpu_core_pct"] = loads
    for name, val in OC_RE.findall(line):
        d[name] = int(val)
    return d


class TegraStats:
    """Background sampler: start(), stop(), samples (list of dicts with 't')."""

    def __init__(self, interval_ms: int = 100, raw_log: Path | None = None):
        self.interval_ms = interval_ms
        self.raw_log = raw_log
        self.samples: list[dict] = []
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> "TegraStats":
        self._proc = subprocess.Popen(["tegrastats", "--interval", str(self.interval_ms)],
                                      stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()
        t_end = time.time() + 5
        while not self.samples and time.time() < t_end:
            time.sleep(0.05)
        if not self.samples:
            raise RuntimeError("tegrastats produced no sample within 5 s")
        return self

    def _reader(self) -> None:
        raw = gzip.open(self.raw_log, "wt") if self.raw_log else None
        assert self._proc and self._proc.stdout
        for line in self._proc.stdout:
            t = time.time()
            s = parse_line(line)
            s["t"] = t
            s["gpu_hz"] = _int(f"{GPU_DEVFREQ}/cur_freq")
            s["emc_hz"] = _int(f"{EMC_DEVFREQ}/cur_freq")
            self.samples.append(s)
            if raw:
                raw.write(f"{t:.6f}\t{line}")
        if raw:
            raw.close()

    def stop(self) -> list[dict]:
        if self._proc:
            self._proc.terminate()
            self._proc.wait(timeout=5)
        if self._thread:
            self._thread.join(timeout=5)
        return self.samples

    def mark(self) -> float:
        return time.time()


def write_csv_gz(samples: list[dict], path: Path) -> None:
    with gzip.open(path, "wt", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for s in samples:
            w.writerow({k: (f"{s[k]:.6f}" if k == "t" else s.get(k)) for k in FIELDS})


def _interp(t0: float, v0: float, t1: float, v1: float, t: float) -> float:
    return v0 if t1 == t0 else v0 + (v1 - v0) * (t - t0) / (t1 - t0)


def integrate(samples: list[dict], key: str, a: float, b: float) -> dict:
    """Energy (mJ) and mean power (mW) of `key` over [a, b] (trapezoid, edges interpolated)."""
    pts = [(s["t"], s[key]) for s in samples if s.get(key) is not None]
    if len(pts) < 2 or pts[0][0] > a or pts[-1][0] < b:
        raise ValueError(f"{key}: samples do not cover window [{a:.3f}, {b:.3f}] "
                         f"(have {pts[0][0] if pts else None} .. {pts[-1][0] if pts else None})")
    inside = [(t, v) for t, v in pts if a < t < b]
    i0 = max(i for i, (t, _) in enumerate(pts) if t <= a)
    i1 = min(i for i, (t, _) in enumerate(pts) if t >= b)
    va = _interp(*pts[i0], *pts[i0 + 1], a) if pts[i0][0] < a else pts[i0][1]
    vb = _interp(*pts[i1 - 1], *pts[i1], b) if pts[i1][0] > b else pts[i1][1]
    seq = [(a, va), *inside, (b, vb)]
    e_mws = sum((t1 - t0) * (v0 + v1) / 2 for (t0, v0), (t1, v1) in zip(seq, seq[1:]))  # mW*s = mJ
    vals = [v for _, v in inside]
    return {"energy_mJ": e_mws, "mean_mW": e_mws / (b - a), "n_samples": len(inside),
            "min_mW": min(vals) if vals else None, "max_mW": max(vals) if vals else None}


def window_stats(samples: list[dict], a: float, b: float) -> dict:
    """Summary of non-power channels over [a, b]."""
    win = [s for s in samples if a <= s["t"] <= b]
    if not win:
        return {}

    def agg(k: str) -> dict | None:
        v = [s[k] for s in win if s.get(k) is not None]
        return {"mean": sum(v) / len(v), "min": min(v), "max": max(v)} if v else None

    first, last = win[0], win[-1]
    gaps = [t1["t"] - t0["t"] for t0, t1 in zip(win, win[1:])]
    return {
        "n_samples": len(win),
        "sample_period_s": {"mean": sum(gaps) / len(gaps), "max": max(gaps)} if gaps else None,
        "gr3d_pct": agg("gr3d_pct"),
        "gpu_hz": agg("gpu_hz"),
        "emc_hz": agg("emc_hz"),
        "cpu_load_mean_pct": agg("cpu_load_mean_pct"),
        "cpu_core_mean_pct": [round(sum(c) / len(c), 1) for c in zip(*(s["cpu_core_pct"] for s in win if s.get("cpu_core_pct")))],
        "ram_used_mb": agg("ram_used_mb"),
        "temp_start_C": {k: first.get(k) for k in ("tj_C", "gpu_C", "cpu_C")},
        "temp_end_C": {k: last.get(k) for k in ("tj_C", "gpu_C", "cpu_C")},
        "temp_max_C": {k: agg(k)["max"] if agg(k) else None for k in ("tj_C", "gpu_C", "cpu_C")},
        "oc_event_cnt_delta": {k: (last.get(k) or 0) - (first.get(k) or 0)
                               for k in ("oc1_event_cnt", "oc2_event_cnt", "oc3_event_cnt")},
    }


RAILS = ("VDD_IN_mW", "VDD_CPU_GPU_CV_mW", "VDD_SOC_mW")


def power_report(samples: list[dict], idle: tuple[float, float], run: tuple[float, float], n_images: int) -> dict:
    """Per rail: idle mean, run mean, energy per image total and increment vs idle (mJ/image)."""
    dur = run[1] - run[0]
    out: dict = {"idle_window_s": idle[1] - idle[0], "run_window_s": dur, "n_images": n_images, "rails": {}}
    for rail in RAILS:
        i = integrate(samples, rail, *idle)
        r = integrate(samples, rail, *run)
        out["rails"][rail.removesuffix("_mW")] = {
            "idle_mean_mW": i["mean_mW"],
            "run_mean_mW": r["mean_mW"],
            "run_min_mW": r["min_mW"],
            "run_max_mW": r["max_mW"],
            "run_energy_J": r["energy_mJ"] / 1000,
            "mJ_per_image_total": r["energy_mJ"] / n_images,
            "mJ_per_image_incremental": (r["mean_mW"] - i["mean_mW"]) * dur / n_images,
        }
    out["idle_stats"] = window_stats(samples, *idle)
    out["run_stats"] = window_stats(samples, *run)
    out["definition"] = ("total = integral of the rail over the run window / images in that window; incremental = "
                         "(run mean - idle mean) * run window / images. Idle = same host, tegrastats running, no "
                         "container, measured just before the run.")
    return out
