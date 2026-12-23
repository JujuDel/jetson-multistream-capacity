"""Rows 1 and 2 of the v2 plan: tables and figure from the overnight runs (stdlib, host). Reads results/ only.
Rules: docs/v2_protocol.md, sections 2 and 5, and A10.   python3 -m bench.v2_curves [--root <session> ...]

  <out>/reps.csv         every repetition that ran, invalid ones included
  <out>/curves.csv       one row per mode, phases and N: verdict, p99 of each repetition, queue, loads, energy
  <out>/predictions.csv  prediction against measurement, per repetition
  <out>/breaks.csv       first N that fails, predicted and measured, and the loads there (candidates, not a conclusion)
  <out>/contention.csv   copy, launch and post: overlap against series at the same N
  <out>/slots.csv        idle time of the stream that one more slot could recover
  docs/figures/v2_p99_vs_n.svg
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "docs")]
from bench.nstream_stats import P99_LIMIT_MS, avoidable_idle  # noqa: E402
from bench.v2_step0 import write_csv  # noqa: E402
from render_v2 import bounds, predicted_ms  # noqa: E402

MODES, PHASES, NS, REPS = ("serial", "overlap"), ("sync", "random"), range(1, 9), range(3)
CONTENTION_PCT, SLOT_IDLE_PCT = 10.0, 2.0
TAG = re.compile(r"_nstream_(serial|overlap)_n(\d+)_(sync|random)(_retry)?$")


def med(v) -> float:
    return statistics.median(v)


def load_rep(path: Path, retry: bool) -> dict:
    r = json.loads(path.read_text())
    w, rs, vin = r["worker"], r["power"]["run_stats"], r["power"]["rails"]["VDD_IN"]
    u, cams = w["utilization"], w["cameras"]
    failed = [k for k, v in {**r["checks"], **w["valid"]}.items() if v is False]
    spin, post, submit = u["cpu_spin_wait_pct"], u["cpu_post_pct"], u["cpu_copy_and_launch_pct"]
    serial = w["mode"] == "serial"
    p50 = {k: w["processed_frames_ms"][k]["p50"] for k in ("copy", "launch", "post", "pre", "infer", "service")}
    return {
        "mode": w["mode"], "phases": w["phases"], "n": w["n_cameras"], "rep": r["rep"], "retry": retry, "valid": not failed,
        "failed_checks": " ".join(failed), "served": w["served"], "worst_p99_ms": w["worst_p99_ms"],
        "worst_camera": w["worst_camera"], "p99_ms_per_camera": [c["p99_ms"] for c in cams],
        "lost_frames": sum(c["n_due"] - c["n_processed"] for c in cams),
        "backlog_start": sum(c["backlog_window_start"] for c in cams), "backlog_end": sum(c["backlog_window_end"] for c in cams),
        "stream_occupied_pct": u["stream_occupied_pct"], "gr3d_pct": rs["gr3d_pct"]["mean"],
        # threads: in series one thread does everything; in overlap T1 copies and launches, T2 waits (spinning) and posts
        "t1_cpu_pct": submit + (post + spin if serial else 0), "t2_cpu_pct": 0.0 if serial else post + spin,
        "of_which_spin_pct": spin, "cpu_core_pct": rs["cpu_core_mean_pct"],
        "frames_processed_in_window": u["n_frames"],
        # energy over the frames the GPU processed in the window: with a queue, those due in it are not the same ones
        "mj_per_img": vin["run_energy_J"] * 1000 / u["n_frames"],
        "mj_per_img_vs_idle": (vin["run_mean_mW"] - vin["idle_mean_mW"]) * w["window_s"] / u["n_frames"],
        "rss_growth_mb": w["process_rss_mb"]["growth"], "gen_lateness_p99_ms": w["generator"]["lateness_p99_ms"],
        **{f"{k}_p50_ms": v for k, v in p50.items()}, "avoidable_idle": idle(path, w),
        "source": str(path.relative_to(REPO)) if path.is_relative_to(REPO) else path.name}


def idle(path: Path, w: dict) -> dict:
    with gzip.open(path.with_name(path.stem + ".frames.csv.gz"), "rt") as f:
        rows = [{"synced_ns": float(r["synced_us"]) if r["synced_us"] else None, "emit_ns": float(r["emit_us"]),
                 "gpu_gap_ms": float(r["gpu_gap_ms"] or 0)} for r in csv.DictReader(f)]
    w0 = w["warmup_s"] * 1e6
    a = avoidable_idle(rows, w0, w0 + w["window_s"] * 1e6)
    return a | {"pct": 100 * a["total_ms"] / (w["window_s"] * 1000)}


def load(roots: list[Path]) -> list[dict]:
    out = []
    for run in sorted(p for root in roots for p in root.glob("*/run.json")):
        if m := TAG.search(run.parent.name):
            out += [load_rep(run.parent / r, bool(m[4])) for r in json.loads(run.read_text())["reps"]]
    if not out:
        raise SystemExit(f"no run of the plan in {[str(r) for r in roots]}")
    return out


def points(reps: list[dict]) -> dict[tuple, list[dict]]:
    """The valid repetitions of each point: one per seed, the first valid one."""
    out: dict[tuple, dict[int, dict]] = {}
    for r in reps:
        if r["valid"]:
            out.setdefault((r["mode"], r["phases"], r["n"]), {}).setdefault(r["rep"], r)
    return {k: [v[i] for i in sorted(v)] for k, v in out.items()}


def verdict(rs: list[dict]) -> str:
    if any(not r["served"] for r in rs):
        return "not served"
    return "served" if len(rs) == len(REPS) else "no verdict (missing repetition)"


def p99(r: dict | None) -> str | float:
    return "" if r is None else "infinite" if r["worst_p99_ms"] is None else round(r["worst_p99_ms"], 2)


def curve_row(key: tuple, rs: list[dict]) -> dict:
    by = {r["rep"]: r for r in rs}
    m = lambda k, nd=1: round(med(r[k] for r in rs), nd)  # noqa: E731
    cores = [round(med(c), 1) for c in zip(*(sorted(r["cpu_core_pct"], reverse=True) for r in rs))]
    return {"mode": key[0], "phases": key[1], "n": key[2], "verdict": verdict(rs),
            **{f"worst_p99_ms_rep{i}": p99(by.get(i)) for i in REPS},
            "lost_frames": " / ".join(str(r["lost_frames"]) for r in rs),
            "backlog_start": " / ".join(str(r["backlog_start"]) for r in rs), "backlog_end": " / ".join(str(r["backlog_end"]) for r in rs),
            "stream_occupied_pct": m("stream_occupied_pct"), "gr3d_pct": m("gr3d_pct"), "t1_cpu_pct": m("t1_cpu_pct"),
            "t2_cpu_pct": m("t2_cpu_pct"), "of_which_spin_pct": m("of_which_spin_pct"),
            "cpu_cores_pct_busiest_first": " ".join(map(str, cores)), "mj_per_img": m("mj_per_img"),
            "mj_per_img_vs_idle": m("mj_per_img_vs_idle"), "rss_growth_mb_max": round(max(r["rss_growth_mb"] for r in rs), 1),
            "sources": " ".join(r["source"] for r in rs)}


def prediction_rows(pts: dict, B: dict) -> list[dict]:
    out = []
    for (mode, ph, n), rs in pts.items():
        for r in rs:
            has = ph == "sync" or mode == "serial"  # section 5 gives nothing for overlap with random phases
            p = predicted_ms(B, mode, n, None if ph == "sync" else r["rep"]) if has else None
            got = r["worst_p99_ms"]
            out.append({"mode": mode, "phases": ph, "n": n, "rep": r["rep"], "predicted_load_pct": round(100 * n * 15 / B["ips"][mode], 1),
                        "predicted_ms": "none in the protocol" if not has else "break" if p is None else round(p, 2),
                        "measured_worst_p99_ms": p99(r), "measured_served": r["served"],
                        "difference_ms": round(got - p, 2) if p is not None and got is not None else "",
                        "served_as_predicted": (p is not None) == r["served"] if has else ""})
    return out


def break_rows(pts: dict, B: dict) -> list[dict]:
    out = []
    for mode in MODES:
        for ph in PHASES:
            v = {n: verdict(pts[mode, ph, n]) for n in NS if (mode, ph, n) in pts}
            fail = next((n for n in v if v[n] == "not served"), None)
            pred = next(n for n in range(1, 20) if n * 15 >= B["ips"][mode])
            last = max((n for n in v if v[n] == "served" and (fail is None or n < fail)), default=None)
            row = {"mode": mode, "phases": ph, "predicted_first_failing_n": pred, "measured_first_failing_n": fail or "none up to 8",
                   "largest_served_n_below_it": last or "", "n_without_verdict": " ".join(str(n) for n in NS if not v.get(n, "no").endswith("served")),
                   "served_again_above_the_break": " ".join(str(n) for n in v if fail and n > fail and v[n] == "served")}
            at = curve_row((mode, ph, fail), pts[mode, ph, fail]) if fail else {}
            out.append(row | {f"at_break_{k}": at.get(k, "") for k in ("stream_occupied_pct", "gr3d_pct", "t1_cpu_pct", "t2_cpu_pct",
                                                                         "of_which_spin_pct", "cpu_cores_pct_busiest_first")})
    return out


def contention_rows(pts: dict) -> list[dict]:
    out = []
    for ph in PHASES:
        for n in NS:
            a, b = pts.get(("serial", ph, n)), pts.get(("overlap", ph, n))
            if a and b:
                row = {"phases": ph, "n": n}
                for k in ("copy", "launch", "post"):
                    s, o = (med(r[f"{k}_p50_ms"] for r in x) for x in (a, b))
                    row |= {f"{k}_serial_ms": round(s, 3), f"{k}_overlap_ms": round(o, 3), f"{k}_change_pct": round(100 * (o / s - 1), 1)}
                out.append(row | {f"above_{CONTENTION_PCT:.0f}_pct": " ".join(
                    k for k in ("copy", "launch", "post") if row[f"{k}_change_pct"] > CONTENTION_PCT) or "none"})
    return out


def slot_rows(pts: dict) -> list[dict]:
    out = []
    for (mode, ph, n), rs in pts.items():
        w = max(rs, key=lambda r: r["avoidable_idle"]["pct"])["avoidable_idle"]
        out.append({"mode": mode, "phases": ph, "n": n, "avoidable_idle_pct_worst_rep": round(w["pct"], 2), "n_gaps": w["n"],
                    "gap_p50_ms": round(w["p50_ms"], 3), "gap_max_ms": round(w["max_ms"], 3),
                    f"below_{SLOT_IDLE_PCT:.0f}_pct": w["pct"] < SLOT_IDLE_PCT if mode == "overlap" else "series, for reference"})
    return out


COLOR = {"serial": "#257de0", "overlap": "#f47230"}  # slots 1 and 2 of the palette of the v1 figure
INK, MUTED, GRID = "#191919", "#666666", "#e5e5e5"


def figure(pts: dict, B: dict, path: Path) -> None:
    """p99 of the worst camera against N, synchronized phases. The worst repetition is plotted: it decides the verdict."""
    W, H, L, R, T, Bo, ymax = 860, 522, 62, 170, 140, 54, 110
    x = lambda n: L + (n - 0.5) * (W - L - R) / 8  # noqa: E731
    y = lambda v: H - Bo - v * (H - Bo - T) / ymax  # noqa: E731
    text = lambda px, py, s, fill=MUTED, extra="": f'<text x="{px:.1f}" y="{py:.1f}" fill="{fill}"{extra}>{s}</text>'  # noqa: E731
    line = lambda x1, y1, x2, y2, c, w, dash="": (f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '  # noqa: E731
                                                f'stroke="{c}" stroke-width="{w}" stroke-linecap="round"' + (f' stroke-dasharray="{dash}"' if dash else "") + "/>")
    ring = lambda cx, cy, c: f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="8.5" fill="none" stroke="{c}" stroke-width="1.5"/>'  # noqa: E731
    s = 4.5
    cross = lambda cx, cy, c: [line(cx - s, cy - s, cx + s, cy + s, c, 2), line(cx - s, cy + s, cx + s, cy - s, c, 2)]  # noqa: E731
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
         'font-family="system-ui, -apple-system, Segoe UI, sans-serif" font-size="13" role="img" '
         'aria-label="p99 latency of the worst camera against the number of cameras, series and overlap, measured and predicted">',
         f'<rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/>',
         text(L, 24, "p99 latency of the worst camera vs number of 15 fps cameras", INK, ' font-size="15" font-weight="600"'),
         text(L, 43, "Synchronized arrivals, FP16, 25 W, worst of 3 repetitions of 60 s")]
    lx = L
    for mode in MODES:
        for what in ("measured", "predicted from v1"):
            o += [line(lx, 64, lx + 24, 64, COLOR[mode], 2), f'<circle cx="{lx + 12}" cy="64" r="4.5" fill="{COLOR[mode]}"/>'] \
                if what == "measured" else [ring(lx + 15, 64, COLOR[mode])]
            o.append(text(lx + 31, 68.5, f"{mode}, {what}"))
            lx += 31 + 7.0 * len(f"{mode}, {what}") + 20
    o += [*cross(L + 12, 86, MUTED), text(L + 31, 90.5, "not served"), ring(L + 134, 86, MUTED),
          text(L + 150, 90.5, "first N predicted to fail, from v1 (a cross inside: it did; empty: it was served)")]
    for v in range(0, 101, 20):
        o += [line(L, y(v), W - R, y(v), GRID, 1), text(L - 9, y(v) + 4.5, str(v), MUTED, ' text-anchor="end"')]
    o += [text(x(n), H - Bo + 20, str(n), MUTED, ' text-anchor="middle"') for n in NS]
    o += [text((L + W - R) / 2, H - 10, "cameras (N)", MUTED, ' text-anchor="middle"'), text(L - 9, T - 14, "ms", MUTED, ' text-anchor="end"')]
    o += [line(L, y(P99_LIMIT_MS), W - R, y(P99_LIMIT_MS), MUTED, 1.5, "6 4"), text(W - R + 8, y(P99_LIMIT_MS) + 4.5, "limit, 100 ms", INK)]
    ends = []
    for mode in MODES:
        c = COLOR[mode]
        pred = [(n, p) for n in NS if (p := predicted_ms(B, mode, n)) is not None]
        o += [ring(x(n), y(p), c) for n, p in pred]  # a dot inside its ring: the prediction holds
        got = {n: pts[mode, "sync", n] for n in NS if (mode, "sync", n) in pts}
        ok = [(n, max(r["worst_p99_ms"] for r in rs)) for n, rs in got.items() if verdict(rs) == "served"]
        o += [line(x(a), y(p), x(b), y(q), c, 2) for (a, p), (b, q) in zip(ok, ok[1:]) if b == a + 1]
        for n, v in ok:
            o.append(f'<circle cx="{x(n):.1f}" cy="{y(v):.1f}" r="4.5" fill="{c}" stroke="#ffffff" stroke-width="2">'
                     f"<title>{mode}, N={n}: {v:.1f} ms</title></circle>")
        if ok:
            ends.append((ok[-1][0], ok[-1][1], mode))
        row_y = T - 26 + 19 * MODES.index(mode)  # above the plot: a camera count that fails has no point on the scale
        for n, rs in got.items():
            if verdict(rs) != "served":
                o += cross(x(n), row_y, c) if verdict(rs) == "not served" else [text(x(n), row_y + 4.5, "?", INK, ' text-anchor="middle"')]
        if (first := next(n for n in range(1, 20) if predicted_ms(B, mode, n) is None)) in NS:
            o.append(ring(x(first), row_y, c))
        o.append(text(W - R + 8, row_y + 4.5, mode, INK))
    for n, v, mode in ends:
        o.append(text(x(n), y(v) - 15, f"{v:.0f} ms", INK, ' font-weight="600" text-anchor="middle"'))
    o.append("</svg>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(o) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, nargs="+", default=None, help="session folder(s); default: the last one")
    ap.add_argument("--out", type=Path, default=Path("results/v2/rows_1_2"))
    ap.add_argument("--figure", type=Path, default=Path("docs/figures/v2_p99_vs_n.svg"))
    a = ap.parse_args()
    roots = a.root or sorted((REPO / "results/v2/curves").glob("2*/"))[-1:]
    reps = load([(REPO / r).resolve() for r in roots])
    pts, B = points(reps), bounds()
    pts = {k: pts[k] for k in sorted(pts, key=lambda k: (MODES.index(k[0]), PHASES.index(k[1]), k[2]))}
    (REPO / a.out).mkdir(parents=True, exist_ok=True)
    write_csv(a.out / "reps.csv", [{k: (" ".join("inf" if x is None else str(round(x, 2)) for x in v) if isinstance(v, list) else
                                        round(v["pct"], 3) if isinstance(v, dict) else round(v, 4) if isinstance(v, float) else v)
                                    for k, v in r.items()} for r in reps])
    write_csv(a.out / "curves.csv", [curve_row(k, rs) for k, rs in pts.items()])
    write_csv(a.out / "predictions.csv", prediction_rows(pts, B))
    breaks = break_rows(pts, B)
    write_csv(a.out / "breaks.csv", breaks)
    if cont := contention_rows(pts):
        write_csv(a.out / "contention.csv", cont)
    slots = slot_rows(pts)
    write_csv(a.out / "slots.csv", slots)
    figure(pts, B, REPO / a.figure)
    print(f"wrote {a.figure}\n{len(reps)} repetitions, {sum(not r['valid'] for r in reps)} invalid")
    for r in breaks:
        print(f"{r['mode']}, {r['phases']}: first failing N = {r['measured_first_failing_n']} (predicted {r['predicted_first_failing_n']})"
              + (f"; no verdict for N = {r['n_without_verdict']}" if r["n_without_verdict"] else ""))
    hot = [f"{r['phases']} N={r['n']}: {r['above_10_pct']}" for r in cont if r["above_10_pct"] != "none"]
    print(f"stages more than {CONTENTION_PCT:.0f} % longer in overlap: {'; '.join(hot) or 'none'}")
    ov = [s for s in slots if s["mode"] == "overlap"]
    if ov:
        worst = max(ov, key=lambda s: s["avoidable_idle_pct_worst_rep"])
        print(f"2 slots {'are enough' if worst['avoidable_idle_pct_worst_rep'] < SLOT_IDLE_PCT else 'are NOT enough'}: avoidable idle time "
              f"{worst['avoidable_idle_pct_worst_rep']} % of the window at worst ({worst['phases']}, N={worst['n']}), threshold {SLOT_IDLE_PCT:.0f} %")


if __name__ == "__main__":
    main()
