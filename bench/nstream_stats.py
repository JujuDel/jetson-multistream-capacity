"""Analysis of an N-stream run from its per-frame records (stdlib only). Definitions: docs/v2_protocol.md, 2 and 7.

A record is a dict with the COLS below; all *_ns are CLOCK_MONOTONIC. A frame that was never processed has None from
take_ns on. Latencies are never pooled across cameras for a verdict.
"""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right

from bench.stats import summarize_ms

COLS = ["cam", "k", "img", "due_ns", "emit_ns", "take_ns", "copied_ns", "launched_ns", "synced_ns", "done_ns",
        "pre_ms", "infer_ms", "d2h_ms", "gpu_gap_ms", "cpu_submit_ns", "cpu_wait_ns", "cpu_post_ns", "n_dets", "crc"]
STAMPS = ["due_ns", "emit_ns", "take_ns", "copied_ns", "launched_ns", "synced_ns", "done_ns"]

P99_LIMIT_MS = 100.0
MAX_LOST_PER_1000 = 1
MAX_BACKLOG_GROWTH = 1
GEN_P99_MS, GEN_P999_MS, GEN_MAX_MS = 0.5, 2.0, 10.0


def pct_inf(sorted_vals: list[float], p: float) -> float:
    """bench.stats.percentile, defined when the last values are infinite (unprocessed frames)."""
    k = (len(sorted_vals) - 1) * p / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    if lo == hi or sorted_vals[lo] == sorted_vals[hi]:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


def finite(x: float) -> float | None:
    """JSON has no infinity: an infinite latency is written as null."""
    return x if math.isfinite(x) else None


def backlog_at(dues: list[int], dones: list[int], t: int) -> int:
    """Frames due but not finished at t (both lists sorted)."""
    return bisect_right(dues, t) - bisect_right(dones, t)


def backlog_median(dues: list[int], dones: list[int], a: int, b: int) -> int:
    """Time-weighted median of the backlog over [a, b): the backlog is a step function, no sampling is needed."""
    cuts = sorted({a, b, *dues[bisect_left(dues, a):bisect_left(dues, b)], *dones[bisect_left(dones, a):bisect_left(dones, b)]})
    held: dict[int, int] = {}
    for x, y in zip(cuts, cuts[1:]):
        lvl = backlog_at(dues, dones, x)
        held[lvl] = held.get(lvl, 0) + y - x
    half, acc = (b - a) / 2, 0
    for lvl in sorted(held):
        acc += held[lvl]
        if acc >= half:
            return lvl
    raise ValueError("empty interval")


def camera_report(cam: int, rows: list[dict], w0: int, w1: int, deadline: int) -> dict:
    """One camera, every frame of the run in `rows` (warmup and drain included: they count in the backlog)."""
    win = [r for r in rows if w0 <= r["due_ns"] < w1]
    lat = sorted((r["done_ns"] - r["due_ns"]) / 1e6 if r["done_ns"] is not None and r["done_ns"] <= deadline
                 else math.inf for r in win)
    lost = sum(map(math.isinf, lat))
    dues = sorted(r["due_ns"] for r in rows)
    dones = sorted(r["done_ns"] for r in rows if r["done_ns"] is not None)
    third = (w1 - w0) // 3
    first, last = backlog_median(dues, dones, w0, w0 + third), backlog_median(dues, dones, w1 - third, w1)
    p99 = pct_inf(lat, 99)
    crit = {"p99_below_limit": p99 < P99_LIMIT_MS, "processed_999_per_1000": lost * 1000 <= MAX_LOST_PER_1000 * len(win),
            "backlog_not_growing": last - first <= MAX_BACKLOG_GROWTH}
    return {"cam": cam, "n_due": len(win), "n_processed": len(win) - lost, "p50_ms": finite(pct_inf(lat, 50)),
            "p99_ms": finite(p99), "max_ms": finite(lat[-1]),
            # just before the edge: with synchronized phases a frame of every camera is due exactly on it
            "backlog_window_start": backlog_at(dues, dones, w0 - 1), "backlog_window_end": backlog_at(dues, dones, w1 - 1),
            "backlog_median_first_third": first, "backlog_median_last_third": last,
            "criteria": crit, "served": all(crit.values())}


def generator_report(rows: list[dict], w0: int, w1: int) -> dict:
    """Lateness of the generator (emit - due) over the window, all cameras together."""
    late = sorted((r["emit_ns"] - r["due_ns"]) / 1e6 for r in sorted(rows, key=lambda r: r["due_ns"])
                  if w0 <= r["due_ns"] < w1)
    p99, p999 = pct_inf(late, 99), pct_inf(late, 99.9)
    crit = {f"p99_below_{GEN_P99_MS}_ms": p99 < GEN_P99_MS, f"p999_below_{GEN_P999_MS}_ms": p999 < GEN_P999_MS,
            f"max_not_above_{GEN_MAX_MS}_ms": late[-1] <= GEN_MAX_MS}
    return {"n": len(late), "lateness_p50_ms": pct_inf(late, 50), "lateness_p99_ms": p99, "lateness_p999_ms": p999,
            "lateness_max_ms": late[-1], "criteria": crit, "ok": all(crit.values())}


def stamps_in_order(r: dict) -> bool:
    s = [r[c] for c in STAMPS if r[c] is not None]
    return all(a <= b for a, b in zip(s, s[1:]))


def durations_ms(r: dict) -> dict:
    """Durations of a processed frame. lateness + queue + service = total; copy, launch, wait and post make service."""
    d = lambda a, b: (r[b] - r[a]) / 1e6  # noqa: E731
    return {"total": d("due_ns", "done_ns"), "lateness": d("due_ns", "emit_ns"), "queue": d("emit_ns", "take_ns"),
            "service": d("take_ns", "done_ns"), "copy": d("take_ns", "copied_ns"), "launch": d("copied_ns", "launched_ns"),
            "launch_to_sync": d("copied_ns", "synced_ns"), "post": d("synced_ns", "done_ns"),
            "pre": r["pre_ms"], "infer": r["infer_ms"], "d2h": r["d2h_ms"]}


def utilization(rows: list[dict], w0: int, w1: int) -> dict:
    """Share of the window, over the frames whose GPU work ended in it. stream_occupied = pre + infer + d2h between CUDA
    events: the stream had a frame in progress. It includes the kernel-by-kernel launches, so it is not the load of the
    GPU (tegrastats GR3D is reported next to it). The wait for the GPU spins (as in v1): its CPU time is not work."""
    win = [r for r in rows if r["synced_ns"] is not None and w0 <= r["synced_ns"] < w1]
    ns = w1 - w0
    share = lambda c, k=1.0: 100 * k * sum(r[c] for r in win) / ns  # noqa: E731
    return {"n_frames": len(win), "stream_occupied_pct": sum(share(c, 1e6) for c in ("pre_ms", "infer_ms", "d2h_ms")),
            "stream_idle_between_frames_pct": share("gpu_gap_ms", 1e6), "cpu_copy_and_launch_pct": share("cpu_submit_ns"),
            "cpu_post_pct": share("cpu_post_ns"), "cpu_spin_wait_pct": share("cpu_wait_ns")}


def avoidable_idle(rows: list[dict], w0: float, w1: float) -> dict:
    """Idle time of the stream before frames that had already been emitted when it became free (protocol, A10): an upper
    bound of what one more slot could recover. `rows` in processing order; any time unit, as long as it is the same."""
    done = [r for r in rows if r["synced_ns"] is not None]
    gaps = [r["gpu_gap_ms"] for p, r in zip(done, done[1:]) if w0 <= r["synced_ns"] < w1 and r["emit_ns"] <= p["synced_ns"]]
    return {"n": len(gaps), "total_ms": sum(gaps), "p50_ms": pct_inf(sorted(gaps), 50) if gaps else 0.0,
            "max_ms": max(gaps, default=0.0)}


def analyze(rows: list[dict], n_cams: int, w0: int, w1: int, deadline: int, n_expected_per_cam: int | None) -> dict:
    """n_expected_per_cam None: closed loop (no schedule, no verdict)."""
    done = [r for r in rows if r["done_ns"] is not None and w0 <= r["due_ns"] < w1 and r["done_ns"] <= deadline]
    out: dict = {"n_images": len(done), "stamps_in_order": all(map(stamps_in_order, rows)),
                 "utilization": utilization(rows, w0, w1)}
    if done:
        ds = [durations_ms(r) for r in done]
        out["processed_frames_ms"] = {k: summarize_ms([d[k] for d in ds]) for k in ds[0]}
    if n_expected_per_cam is None:
        return out
    by_cam = {c: [r for r in rows if r["cam"] == c] for c in range(n_cams)}
    cams = [camera_report(c, rs, w0, w1, deadline) for c, rs in by_cam.items()]
    worst = max(cams, key=lambda c: (math.inf if c["p99_ms"] is None else c["p99_ms"], c["n_due"] - c["n_processed"], c["cam"]))
    out |= {"cameras": cams, "served": all(c["served"] for c in cams), "worst_camera": worst["cam"],
            "worst_p99_ms": worst["p99_ms"], "backlog_window_start_total": sum(c["backlog_window_start"] for c in cams),
            "each_camera_has_all_its_frames": all(
                c["n_due"] == n_expected_per_cam and [r["k"] for r in by_cam[c["cam"]]] == list(range(len(by_cam[c["cam"]])))
                for c in cams)}
    return out
