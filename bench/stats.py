"""Latency statistics, stdlib only (shared by workers and the host-side summary)."""

from __future__ import annotations

import math

PCTS = (50, 90, 99)


def percentile(sorted_vals: list[float], p: float) -> float:
    """Linear interpolation between closest ranks (same as numpy's default 'linear' method)."""
    if not sorted_vals:
        raise ValueError("empty")
    k = (len(sorted_vals) - 1) * p / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (k - lo)


def summarize_ms(vals: list[float]) -> dict:
    s = sorted(vals)
    n = len(s)
    mean = sum(s) / n
    std = math.sqrt(sum((v - mean) ** 2 for v in s) / (n - 1)) if n > 1 else 0.0
    out = {"n": n, "mean": mean, "std": std, "min": s[0], "max": s[-1]}
    out.update({f"p{p}": percentile(s, p) for p in PCTS})
    return out
