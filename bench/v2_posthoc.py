"""Rows 1 and 2 of the v2 plan, analysis written AFTER reading the results (stdlib, host). Reads the overnight runs only.
It explains the measurements and changes no verdict: those come from bench/v2_curves.py.   python3 -m bench.v2_posthoc

  <out>/capacity.csv        frames per second when the queue never empties, and the time per frame it implies
  <out>/queue_drift.csv     overlap, N = 7: is the latency of the last camera stable during the window?
  <out>/copy_context.csv    overlap: duration of the copy according to what ran at the same time (post, GPU)
  <out>/generator_late.csv  every burst of frames emitted more than 1 ms late, all runs: when, and its phase in a 1.024 s period
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import statistics
import time
from pathlib import Path

from bench.core_stalls import TICKS_S, UEVENT_PHASE_S
from bench.v2_curves import REPO, TAG
from bench.v2_step0 import write_csv

NOMINAL = 15.0
LATE_MS, BURST_US = 1.0, 20_000
STAMPS = ("due", "emit", "take", "copied", "launched", "synced", "done")
med = statistics.median


def runs(root: Path, tag=TAG):
    """(tag, metadata, frames in processing order) of every repetition, invalid ones included."""
    for run in sorted(root.glob("*/run.json")):
        if tag.search(run.parent.name):
            for name in json.loads(run.read_text())["reps"]:
                p = run.parent / name
                r = json.loads(p.read_text())
                w = r["worker"]
                with gzip.open(p.with_name(p.stem + ".frames.csv.gz"), "rt") as f:
                    fr = [{"cam": int(x["cam"]), "k": int(x["k"]), **{s: float(x[f"{s}_us"]) if x[f"{s}_us"] else None for s in STAMPS},
                           **{c: float(x[c]) if x[c] else None for c in ("pre_ms", "infer_ms", "d2h_ms", "gpu_gap_ms")}}
                          for x in csv.DictReader(f)]
                yield {"mode": w["mode"], "phases": w["phases"], "n": w["n_cameras"], "rep": r["rep"],
                       "retry": run.parent.name.endswith("_retry"), "valid": w["valid"]["ok"], "w0": w["warmup_s"] * 1e6,
                       "w1": (w["warmup_s"] + w["window_s"]) * 1e6, "t0_unix": w["window_start_unix"] - w["warmup_s"],
                       "served": w["served"], "frames": fr, "source": str(p.relative_to(REPO))}


def key(r: dict) -> dict:
    return {k: r[k] for k in ("mode", "phases", "n", "rep", "retry", "valid")}


def capacity(r: dict) -> dict | None:
    """Only where the queue never empties in the window: there the rate is the capacity, not the demand."""
    if r["served"]:
        return None
    w = [f for f in r["frames"] if f["synced"] is not None and r["w0"] <= f["synced"] < r["w1"]]
    rate = len(w) / (r["w1"] - r["w0"]) * 1e6
    return key(r) | {"img_per_s": round(rate, 2), "ms_per_img": round(1000 / rate, 3), "cameras_at_15_fps": round(rate / NOMINAL, 3),
                     **{f"{k}_mean": round(statistics.fmean(f[k] for f in w), 3) for k in ("pre_ms", "infer_ms", "d2h_ms", "gpu_gap_ms")},
                     "source": r["source"]}


def drift(r: dict) -> dict:
    last = max(f["cam"] for f in r["frames"])
    pts = [(f["due"], (f["done"] - f["due"]) / 1e3) for f in r["frames"] if f["cam"] == last and r["w0"] <= f["due"] < r["w1"]]
    mx, my = statistics.fmean(x for x, _ in pts), statistics.fmean(y for _, y in pts)
    slope = sum((x - mx) * (y - my) for x, y in pts) / sum((x - mx) ** 2 for x, _ in pts)
    third = (r["w1"] - r["w0"]) / 3
    return key(r) | {"camera": last, "median_first_third_ms": round(med(y for x, y in pts if x < r["w0"] + third), 3),
                     "median_last_third_ms": round(med(y for x, y in pts if x >= r["w1"] - third), 3),
                     "slope_ms_per_min": round(slope * 6e7, 3), "max_all_cameras_ms": round(max(
                         (f["done"] - f["due"]) / 1e3 for f in r["frames"] if r["w0"] <= f["due"] < r["w1"]), 2), "source": r["source"]}


def copy_context(rs: list[dict]) -> list[dict]:
    """A copy overlaps post if a frame before it was between synced and done for more than 0.1 ms of the copy; the GPU is
    busy if a frame before it was still running 0.1 ms after the copy started."""
    out: dict[tuple, dict[str, list[float]]] = {}
    for r in rs:
        fr = [f for f in r["frames"] if f["done"] is not None]
        g = out.setdefault((r["phases"], r["n"]), {})
        for i, f in enumerate(fr):
            if not r["w0"] <= f["take"] < r["w1"]:
                continue
            before = fr[max(0, i - 3):i]
            post = sum(max(0.0, min(b["done"], f["copied"]) - max(b["synced"], f["take"])) for b in before) > 100
            gpu = any(b["synced"] > f["take"] + 100 for b in before)
            g.setdefault({(0, 0): "nothing", (0, 1): "gpu", (1, 0): "post", (1, 1): "post_and_gpu"}[post, gpu], []).append(
                (f["copied"] - f["take"]) / 1e3)
    rows = []
    for (ph, n), g in sorted(out.items(), key=lambda x: (x[0][0] != "sync", x[0][1])):
        row = {"phases": ph, "n": n}
        for c in ("nothing", "gpu", "post", "post_and_gpu"):
            v = g.get(c, [])
            row |= {f"with_{c}_n": len(v), f"with_{c}_p50_ms": round(med(v), 3) if len(v) >= 100 else ""}
        rows.append(row)
    return rows


def late_bursts(r: dict) -> list[dict]:
    out: list[dict] = []
    for f in sorted(r["frames"], key=lambda f: f["due"]):
        ms = (f["emit"] - f["due"]) / 1e3
        if ms <= LATE_MS:
            continue
        if out and f["due"] - out[-1]["_due"] < BURST_US:
            b = out[-1]
            b["frames"], b["max_lateness_ms"], b["_due"] = b["frames"] + 1, max(b["max_lateness_ms"], round(ms, 2)), f["due"]
            continue
        end = r["t0_unix"] + f["emit"] / 1e6  # the stall is over when the first late frame goes out
        ph = end % TICKS_S
        out.append(key(r) | {"in_window": r["w0"] <= f["due"] < r["w1"], "s_after_t0": round(f["due"] / 1e6, 3),
                             "local_time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(end)), "frames": 1,
                             "max_lateness_ms": round(ms, 2), "phase_in_1.024_s": round(ph, 3),
                             "at_tj_thermal_uevent": UEVENT_PHASE_S[0] <= ph <= UEVENT_PHASE_S[1], "_due": f["due"], "_end": end})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=None, help="session folder; default: the last one of results/v2/curves")
    ap.add_argument("--out", type=Path, default=Path("results/v2/rows_1_2"))
    a = ap.parse_args()
    root = REPO / a.root if a.root else sorted((REPO / "results/v2/curves").glob("2*/"))[-1]
    cap, dr, late, ov = [], [], [], []
    for r in runs(root):
        if c := capacity(r):
            cap.append(c)
        if (r["mode"], r["n"]) == ("overlap", 7):
            dr.append(drift(r))
        late += late_bursts(r)
        if r["mode"] == "overlap" and r["valid"]:
            ov.append(r)
    write_csv(a.out / "capacity.csv", cap)
    write_csv(a.out / "queue_drift.csv", dr)
    write_csv(a.out / "copy_context.csv", copy_context(ov))
    ends = [b["_end"] for b in late]
    write_csv(a.out / "generator_late.csv", [{k: v for k, v in b.items() if k[0] != "_"} for b in late])
    v = [c["img_per_s"] for c in cap if c["mode"] == "overlap" and c["valid"]]
    print(f"overlap, queue never empty: {min(v)} to {max(v)} img/s over {len(v)} valid repetitions; 7 cameras ask for 105")
    R = math.hypot(*(statistics.fmean(fn(2 * math.pi * (t - ends[0]) / TICKS_S) for t in ends) for fn in (math.cos, math.sin)))
    print(f"{len(late)} late bursts; {sum(b['at_tj_thermal_uevent'] for b in late)} at the phase of the tj-thermal uevents; phase "
          f"concentration in a {TICKS_S} s period R = {R:.2f} (Rayleigh p = {math.exp(-len(ends) * R * R):.0e})")


if __name__ == "__main__":
    main()
