"""Rows 3 to 5 of the v2 plan: choice of the last runs during the night, tables afterwards (stdlib, host). Reads results/ only.
Rules: docs/v2_protocol.md, A14 to A20.   python3 -m bench.v2_configs [--root <session>]

  --gate-graph           A14: inference p50 of the CUDA graph in closed loop; exit 1 if out of tolerance
  --choose               A16: prints "<configuration> <N>" for the last 10-minute runs, or "none"
  --held <cfg> <N>       exit 0 if this 10-minute run is valid and served
  (default)              <out>/reps.csv            every 60 s run, invalid ones included
                         <out>/curves.csv          per configuration, phases and N: verdict, p99, queue, loads, energy
                         <out>/predictions.csv     section 5 and A1, then A15 (revised), against the measurement
                         <out>/ten_minutes.csv     the 10-minute runs: verdict, drift of the latency, temperature
                         <out>/saturation.csv      A17: base against float_resize, same N, synchronized
                         <out>/capacity.csv        A17: throughput where the queue never empties (runs not served)
                         <out>/ten_minutes_by_minute.csv   the 10-minute runs: latency, backlog, temperature, clocks
Base configuration (60 s): rows 1 and 2, overlap (--base, default results/v2/curves/<first session>).
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import re
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "docs")]
from bench import v2_curves as vc  # noqa: E402
from bench.v2_posthoc import capacity, drift, runs  # noqa: E402
from bench.v2_step0 import GATE_PCT, write_csv  # noqa: E402

CONFIGS = {("v1", False): "base", ("float_resize", False): "fr", ("v1", True): "graph", ("float_resize", True): "fr_graph"}
NAMES = {"base": "overlap", "fr": "overlap + float_resize", "graph": "overlap + CUDA graph", "fr_graph": "overlap + both"}
PHASES = ("sync", "random")
TAG = re.compile(r"_nstream_(base|fr|graph|fr_graph)_n(\d+)_(sync|random)(_10min)?(_retry)?$")
med = statistics.median


def load(root: Path) -> tuple[list[dict], list[dict]]:
    """(60 s runs, 10-minute runs). The configuration is the one the worker recorded; the folder name must agree."""
    short, long_ = [], []
    for run in sorted(root.glob("*/run.json")):
        if not (m := TAG.search(run.parent.name)):
            continue
        for name in json.loads(run.read_text())["reps"]:
            w = json.loads((run.parent / name).read_text())["worker"]
            cfg = CONFIGS[w["pre"], bool(w["cuda_graph"])]
            if (cfg, w["n_cameras"], w["phases"], w["mode"], w["n_slots"]) != (m[1], int(m[2]), m[3], "overlap", 2):
                raise SystemExit(f"{run.parent.name}: the run is not what its name says")
            (long_ if m[4] else short).append(vc.load_rep(run.parent / name, bool(m[5])) | {"config": cfg})
    return short, long_


def points(reps: list[dict]) -> dict[tuple, list[dict]]:
    """Valid repetitions of each point (configuration, phases, N): the first valid one of each seed."""
    out: dict[tuple, dict[int, dict]] = {}
    for r in reps:
        if r["valid"]:
            out.setdefault((r["config"], r["phases"], r["n"]), {}).setdefault(r["rep"], r)
    return {k: [v[i] for i in sorted(v)] for k, v in sorted(out.items(), key=lambda x: (list(NAMES).index(x[0][0]), PHASES.index(x[0][1]), x[0][2]))}


def planned(cfg: str) -> range:
    return range(6, 10 if cfg == "fr_graph" else 9)


def largest_served(pts: dict, cfg: str, phases: str = "sync") -> int | None:
    """Largest N served below the first N that is not. An N without verdict counts as not served."""
    best = None
    for n in planned(cfg):
        rs = pts.get((cfg, phases, n))
        if not rs or vc.verdict(rs) != "served":
            break
        best = n
    return best


def choose(pts: dict) -> tuple[str, int] | None:
    """A16: the configuration with the largest N served, synchronized; if equal, the lowest occupancy of the stream at that N."""
    c = [(-n, med(r["stream_occupied_pct"] for r in pts[cfg, "sync", n]), cfg) for cfg in ("fr", "graph", "fr_graph") if (n := largest_served(pts, cfg))]
    if not c:
        return None
    n, _, cfg = min(c)
    return cfg, -n


def held(long_: list[dict], cfg: str, n: int) -> bool:
    return any(r["valid"] and r["served"] for r in long_ if (r["config"], r["n"]) == (cfg, n))


def gate_graph(root: Path, tag: str) -> bool:
    from bench.v2_step0 import v1_baselines

    found = sorted(root.glob(f"*_nstream_{tag}/run.json"))
    if len(found) != 1:
        raise SystemExit(f"expected one finished run *_nstream_{tag} in {root}, found {len(found)}")
    ws = [json.loads((found[0].parent / r).read_text())["worker"] for r in json.loads(found[0].read_text())["reps"]]
    if not all(w["cuda_graph"] and w["valid"]["ok"] and w["detections"]["n_different"] == 0 for w in ws):
        print("A14: FAIL, a repetition is invalid or ran without CUDA graph")
        return False
    b, got = v1_baselines()["fp16"], med(w["processed_frames_ms"]["infer"]["p50"] for w in ws)
    ok = abs(got - b["graph_p50_ms"]) <= GATE_PCT / 100 * b["graph_p50_ms"]
    print(f"A14: {'pass' if ok else 'FAIL'}, inference p50 {got:.3f} ms with CUDA graph in the pipeline, {b['graph_p50_ms']:.3f} +/- {GATE_PCT:.0f} % "
          f"expected, {b['infer_p50_ms']:.3f} without; {len(ws)} repetitions, detections identical")
    return ok


def predictions(pts: dict) -> list[dict]:
    """First N that fails and worst synchronized p99: section 5 and A1 (from v1), A15 (from rows 1 and 2), measured."""
    from render_v2 import FPS, bounds, revised, revised_ms

    B = bounds()
    b = B["b"]["fp16"]
    v1_ms = {"base": B["gpu_ms"], "fr": B["fr_ms"], "graph": B["gpu_ms"] - b["infer_p50_ms"] + b["graph_p50_ms"],
             "fr_graph": B["fr_ms"] - b["infer_p50_ms"] + b["graph_p50_ms"]}
    R, rows = revised(B["b"]), []
    fmt = lambda v: "break" if v is None else round(v, 2)  # noqa: E731
    for (cfg, ph, n), rs in pts.items():
        if ph != "sync" or n not in planned(cfg):
            continue
        old = None if n * FPS * v1_ms[cfg] >= 1000 else B["cpu_ms"] + n * v1_ms[cfg]
        new = revised_ms(R, cfg, n)
        p = [r["worst_p99_ms"] for r in rs]
        worst = None if None in p else max(p)
        rows.append({"config": NAMES[cfg], "n": n, "predicted_from_v1_ms": fmt(old), "revised_ms": fmt(new), "revised_load_pct": round(
            n * FPS * (R["ms"] - R["saving"][cfg]) / 10, 1), "measured_verdict": vc.verdict(rs), "measured_worst_p99_ms": "infinite" if worst is None else round(worst, 2),
            "difference_to_v1_prediction_ms": round(worst - old, 2) if worst and old else "", "difference_to_revised_ms": round(worst - new, 2) if worst and new else "",
            "verdict_as_predicted_from_v1": (old is not None) == (vc.verdict(rs) == "served"), "verdict_as_revised": (new is not None) == (vc.verdict(rs) == "served")})
    return rows


def saturation(pts: dict) -> tuple[list[dict], str]:
    """A17: float_resize against the base, synchronized. The conclusion is "GPU or shared memory" (A20)."""
    rows, lower = [], []
    for n in (6, 7, 8):
        a, b = pts.get(("base", "sync", n), []), pts.get(("fr", "sync", n), [])
        pa, pb = ([r["worst_p99_ms"] for r in x] for x in (a, b))
        ok = len(pa) == len(pb) == 3 and None not in pa + pb and max(pb) < min(pa)
        lower.append(ok)
        m = lambda rs, k: round(med(r[k] for r in rs), 3) if rs else ""  # noqa: E731
        rows.append({"n": n, "base_verdict": vc.verdict(a) if a else "", "float_resize_verdict": vc.verdict(b) if b else "",
                     "base_worst_p99_ms": " / ".join(str(vc.p99(r)) for r in a), "float_resize_worst_p99_ms": " / ".join(str(vc.p99(r)) for r in b),
                     "every_float_resize_rep_below_every_base_rep": ok,
                     **{f"{k}_{c}": m(rs, k) for k in ("pre_p50_ms", "infer_p50_ms", "launch_p50_ms", "t1_cpu_pct", "stream_occupied_pct", "gr3d_pct") for c, rs in (("base", a), ("float_resize", b))}})
    n8 = rows[2]["float_resize_verdict"] == "served" and rows[2]["base_verdict"] == "not served"
    if n8 or (lower[0] and lower[1]):
        return rows, "confirmed: GPU or shared memory (" + ("N = 8 becomes served" if n8 else "p99 lower at N = 6 and N = 7") + ")"
    return rows, "not confirmed" if all(r["float_resize_verdict"] for r in rows) else "no float_resize run: not tested"


def by_minute(r: dict, cfg: str) -> list[dict]:
    """A 10-minute run, minute by minute. Latency: frames due in the minute, last camera (median) and all cameras (max)."""
    with gzip.open((REPO / r["source"]).with_suffix(".power.csv.gz"), "rt") as f:
        pw = [{k: float(v) for k, v in x.items() if v} for x in csv.DictReader(f)]
    last, rows = max(f["cam"] for f in r["frames"]), []
    for i in range(math.ceil((r["w1"] - r["w0"]) / 6e7)):
        a, b = r["w0"] + i * 6e7, min(r["w0"] + (i + 1) * 6e7, r["w1"])
        due = [f for f in r["frames"] if a <= f["due"] < b]
        ms = [((f["done"] - f["due"]) / 1e3, f["cam"]) for f in due if f["done"] is not None]
        p = [x for x in pw if a <= (x["t"] - r["t0_unix"]) * 1e6 < b]
        rows.append({"config": NAMES[cfg], "n": r["n"], "minute": i + 1, "median_last_camera_ms": round(med(v for v, c in ms if c == last), 2) if any(c == last for _, c in ms) else "",
                     "max_all_cameras_ms": round(max(v for v, _ in ms), 2) if ms else "", "frames_not_processed": len(due) - len(ms),
                     "backlog_at_end": sum(f["due"] < b and (f["done"] is None or f["done"] >= b) for f in r["frames"]),
                     "tj_mean_C": round(statistics.fmean(x["tj_C"] for x in p), 2), "gpu_mhz_min": round(min(x["gpu_hz"] for x in p) / 1e6),
                     "vdd_in_mean_w": round(statistics.fmean(x["VDD_IN_mW"] for x in p) / 1e3, 2), "source": r["source"]})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=None, help="session folder; default: the last one of results/v2/configs")
    ap.add_argument("--base", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("results/v2/rows_3_5"))
    ap.add_argument("--gate-graph", action="store_true")
    ap.add_argument("--closed-tag", default="graph_n1_closed")
    ap.add_argument("--choose", action="store_true")
    ap.add_argument("--held", nargs=2, metavar=("CFG", "N"))
    a = ap.parse_args()
    root = (REPO / a.root).resolve() if a.root else sorted((REPO / "results/v2/configs").glob("2*/"))[-1]
    if a.gate_graph:
        sys.exit(not gate_graph(root, a.closed_tag))
    short, long_ = load(root)
    if a.held:
        sys.exit(not held(long_, a.held[0], int(a.held[1])))
    pts = points(short)
    best = choose(pts)
    if a.choose:
        print(*(best or ("none",)))
        return
    base_root = (REPO / a.base).resolve() if a.base else sorted((REPO / "results/v2/curves").glob("2*/"))[0]
    pts = points([r | {"config": "base"} for r in vc.load([base_root]) if r["mode"] == "overlap"] + short)
    flat = lambda r: {k: (" ".join("inf" if x is None else str(round(x, 2)) for x in v) if isinstance(v, list) else round(v["pct"], 3)  # noqa: E731
                          if isinstance(v, dict) else round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
    (REPO / a.out).mkdir(parents=True, exist_ok=True)
    write_csv(a.out / "reps.csv", [flat(r) for r in short])
    write_csv(a.out / "curves.csv", [{"config": NAMES[k[0]]} | vc.curve_row(("overlap", *k[1:]), rs) for k, rs in pts.items() if k[2] >= 6])
    write_csv(a.out / "predictions.csv", pred := predictions(pts))
    sat, conclusion = saturation(pts)
    write_csv(a.out / "saturation.csv", sat)
    tags = {r["source"]: r for r in long_}
    rows, minutes, cap, names = [], [], [], {r["source"]: r["config"] for r in short + long_}
    for r in runs(root, TAG):
        if c := capacity(r):
            cap.append({"config": NAMES[names[r["source"]]]} | c | {"window_s": round((r["w1"] - r["w0"]) / 1e6)})
        if s := tags.get(r["source"]):
            minutes += by_minute(r, s["config"])
            w = json.loads((REPO / r["source"]).read_text())["power"]["run_stats"]
            rows.append({"config": NAMES[s["config"]], "n": s["n"], "retry": s["retry"], "valid": s["valid"], "failed_checks": s["failed_checks"],
                         "held": s["valid"] and s["served"], "worst_p99_ms": vc.p99(s), "lost_frames": s["lost_frames"], "backlog_start": s["backlog_start"],
                         "backlog_end": s["backlog_end"], **({k: v for k, v in drift(r).items() if k.startswith(("median", "slope", "max"))} if s["lost_frames"] == 0 else {}),
                         "img_per_s_if_never_empty": (capacity(r) or {}).get("img_per_s", ""), "tj_start_C": w["temp_start_C"]["tj_C"], "tj_max_C": w["temp_max_C"]["tj_C"],
                         "stream_occupied_pct": round(s["stream_occupied_pct"], 1), "mj_per_img": round(s["mj_per_img"], 1), "source": s["source"]})
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        write_csv(a.out / "ten_minutes.csv", [{k: r.get(k, "") for k in keys} for r in rows])
        write_csv(a.out / "ten_minutes_by_minute.csv", minutes)
    if cap:
        write_csv(a.out / "capacity.csv", cap)
    print(f"{len(short)} runs of 60 s, {sum(not r['valid'] for r in short)} invalid; {len(rows)} of 10 minutes")
    for r in pred:
        print(f"{r['config']}, N={r['n']}: {r['measured_verdict']}, worst p99 {r['measured_worst_p99_ms']} ms (from v1 {r['predicted_from_v1_ms']}, revised {r['revised_ms']})")
    print(f"choice of A16: {' N='.join(map(str, best)) if best else 'none'}\nsaturation (A17): {conclusion}")
    for r in rows:
        print(f"10 minutes, {r['config']}, N={r['n']}: held={r['held']} valid={r['valid']} worst p99 {r['worst_p99_ms']} ms")


if __name__ == "__main__":
    main()
