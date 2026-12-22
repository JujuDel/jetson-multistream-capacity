"""Arrival schedule of N cameras at 15 fps and the frame descriptor sent to the worker (stdlib only).

Frame k of camera c is due at T0 + phase_c + k/15 s (docs/v2_protocol.md, section 2). The schedule is absolute, in
integer nanoseconds from T0; it is computed before the run and never depends on the processing.
Order: by due time, then by camera number. With synchronized phases the last camera is therefore always the last served.
"""

from __future__ import annotations

import random
import struct
from typing import NamedTuple

FPS = 15
N_MAX = 12  # phases are always drawn for all of them, in order: camera c keeps its phase when N grows
NS = 1_000_000_000

# camera, image index, frame number, due, emit (CLOCK_MONOTONIC, ns), sequence number
DESC = struct.Struct("<HHiqqq")
assert DESC.size == 32


class Frame(NamedTuple):
    due: int  # ns from T0
    cam: int
    k: int


def phases_ns(n: int, mode: str, seed: int | None = None) -> list[int]:
    if not 1 <= n <= N_MAX:
        raise ValueError(f"n must be 1..{N_MAX}")
    if mode == "sync":
        return [0] * n
    if mode == "random":
        rng = random.Random(seed)
        return [int(rng.random() * NS / FPS) for _ in range(N_MAX)][:n]
    raise ValueError(mode)


def schedule(phases: list[int], total_s: float) -> list[Frame]:
    """Every frame due in [0, total_s) from T0."""
    end = round(total_s * NS)
    out = []
    for cam, ph in enumerate(phases):
        k = 0
        while (due := ph + round(k * NS / FPS)) < end:
            out.append(Frame(due, cam, k))
            k += 1
    out.sort()
    return out


def frames_per_camera(duration_s: float) -> int:
    """Due frames of one camera in a window of duration_s; the window must be a whole number of periods."""
    n = round(duration_s * FPS)
    if abs(n - duration_s * FPS) > 1e-9:
        raise ValueError(f"{duration_s} s is not a whole number of 1/{FPS} s periods")
    return n
