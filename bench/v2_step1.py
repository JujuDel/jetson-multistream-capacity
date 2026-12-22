"""v2 step 1: validation of the N-stream worker and generator, from results files only (stdlib, host).
Rules and thresholds: docs/v2_protocol.md, section 7, A4 and A8.

  --gate-closed   only the closed-loop comparison with v1; exit 1 if it fails (the script then stops)
  (default)       every check -> <out>/validation_n1.csv and <out>/cameras.csv; exit 1 if a blocking check fails
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from bench.v2_step0 import REPO, V1_RUNS, med, write_csv

GATE_PCT, STAGE_MS, GEN_LOAD_GAP_MS = 2.0, 0.05, 0.2
STAGES = ("copy", "pre", "infer", "d2h", "launch_to_sync", "post")


def load(root: Path, tag: str) -> tuple[Path, list[dict]]:
    found = sorted((REPO / root).glob(f"*_nstream_{tag}/run.json"))
    if len(found) != 1:
        raise SystemExit(f"expected one finished run *_nstream_{tag} in {root}, found {len(found)}")
    d = found[0].parent
    return d.relative_to(REPO), [json.loads((d / r).read_text()) for r in json.loads(found[0].read_text())["reps"]]


def v1() -> tuple[str, dict]:
    d = REPO / "results/bench" / V1_RUNS["fp16"][1]
    ws = [json.loads((d / r).read_text())["worker"] for r in json.loads((d / "run.json").read_text())["reps"]]
    return str(d.relative_to(REPO)), {"throughput": med(w["throughput_img_s"] for w in ws),
                                      **{s: med(w["latency_ms"][s]["p50"] for w in ws) for s in ("total", *STAGES)}}


def row(check: str, expected: str, measured: str, ok: bool | None, source) -> dict:
    return {"check": check, "expected": expected, "measured": measured,
            "verdict": "result, no gate" if ok is None else "pass" if ok else "FAIL", "source": str(source)}


def closed_checks(root: Path, tag: str = "n1_closed") -> list[dict]:
    ref_src, ref = v1()
    d, reps = load(root, tag)
    ws = [r["worker"] for r in reps]
    got = {"throughput": med(w["throughput_img_s"] for w in ws),
           **{s: med(w["processed_frames_ms"][s]["p50"] for w in ws) for s in ("total", *STAGES)}}
    out = []
    for k, v in got.items():
        tol = ref[k] * GATE_PCT / 100 if k in ("total", "throughput") else max(ref[k] * GATE_PCT / 100, STAGE_MS)
        unit = "img/s" if k == "throughput" else "ms p50"
        out.append(row(f"closed loop, N=1: {k}", f"{ref[k]:.3f} +/- {tol:.3f} {unit} (v1: {ref_src})",
                       f"{v:.3f} ({100 * (v / ref[k] - 1):+.1f} %)", abs(v - ref[k]) <= tol, d))
    return out


def all_checks(root: Path) -> tuple[list[dict], list[dict]]:
    out = closed_checks(root)
    runs = {t: load(root, t) for t in ("n1_closed", "n8_null", "n8_serial", "n1_gen", "n1_virtual")}
    for t, (d, reps) in runs.items():
        bad = [f"rep{r['rep']}: {k}" for r in reps for k, v in {**r["worker"]["valid"], **r["checks"]}.items() if v is False]
        out.append(row(f"{t}: run valid", "every check of every repetition", "; ".join(bad) or f"{len(reps)} rep", not bad, d))
    det = [r["worker"]["detections"] for _, reps in runs.values() for r in reps if "detections" in r["worker"]]
    out.append(row("detections equal to v1", "0 different", f"{sum(x['n_different'] for x in det)} different out of "
                   f"{sum(x['n_checked'] for x in det)}", all(x["n_different"] == 0 for x in det), root))

    gen = {t: [r["worker"]["generator"] for r in runs[t][1]] for t in ("n8_null", "n8_serial", "n1_gen")}
    p99 = {t: med(g["lateness_p99_ms"] for g in gs) for t, gs in gen.items()}
    gap = p99["n8_serial"] - p99["n8_null"]
    out.append(row("generator p99 lateness at N=8, loaded - alone", f"|gap| < {GEN_LOAD_GAP_MS} ms",
                   f"{p99['n8_serial']:.3f} - {p99['n8_null']:.3f} = {gap:+.3f} ms", abs(gap) < GEN_LOAD_GAP_MS,
                   f"{runs['n8_serial'][0]}; {runs['n8_null'][0]}"))
    for t, gs in gen.items():
        out.append(row(f"{t}: generator lateness", "p99 < 0.5, p99.9 < 2, max <= 10 ms", "p99 "
                       f"{max(g['lateness_p99_ms'] for g in gs):.3f}, p99.9 {max(g['lateness_p999_ms'] for g in gs):.3f}, max "
                       f"{max(g['lateness_max_ms'] for g in gs):.3f} ms (worst rep)", all(g["ok"] for g in gs), runs[t][0]))
    out.append(row("N=8 in series breaks", "not served", f"served={[r['worker']['served'] for r in runs['n8_serial'][1]]}",
                   not any(r["worker"]["served"] for r in runs["n8_serial"][1]), runs["n8_serial"][0]))

    m = {t: {k: med(r["worker"]["processed_frames_ms"][k]["p50"] for r in runs[t][1]) for k in ("total", "service", "queue", "lateness")}
         for t in ("n1_closed", "n1_gen", "n1_virtual")}
    w99 = {t: [r["worker"]["worst_p99_ms"] for r in runs[t][1]] for t in ("n1_gen", "n1_virtual")}
    g, v = m["n1_gen"], m["n1_virtual"]
    ms = lambda x: "infinite" if x is None else f"{x:.2f}"  # noqa: E731
    out.append(row("N=1 at 15 fps: latency", "12 ms (protocol, section 5)", f"p50 {g['total']:.2f}, p99 per rep "
                   f"{' / '.join(map(ms, w99['n1_gen']))} ms", None, runs["n1_gen"][0]))
    out.append(row("N=1 at 15 fps: service time vs closed loop", "a little longer [H]",
                   f"{g['service']:.2f} vs {m['n1_closed']['service']:.2f} ms ({100 * (g['service'] / m['n1_closed']['service'] - 1):+.1f} %)",
                   None, runs["n1_gen"][0]))
    out.append(row("cost of generator + pipe at N=1 (gen - virtual), p50", "", f"{g['total'] - v['total']:+.3f} ms", None,
                   f"{runs['n1_gen'][0]}; {runs['n1_virtual'][0]}"))
    cams = [{"run": str(d), "rep": r["rep"], **{k: c[k] for k in c if k != "criteria"}, **c["criteria"],
             "cpu_core_mean_pct": " ".join(map(str, r["power"]["run_stats"]["cpu_core_mean_pct"]))}
            for d, reps in runs.values() for r in reps for c in r["worker"].get("cameras", [])]
    return out, cams


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gate-closed", action="store_true")
    ap.add_argument("--closed-tag", default="n1_closed", help="with --gate-closed: tag of the run to check")
    ap.add_argument("--root", type=Path, default=Path("results/v2/nstream"))
    ap.add_argument("--out", type=Path, default=Path("results/v2/step1"))
    a = ap.parse_args()
    if a.gate_closed:
        rows = closed_checks(a.root, a.closed_tag)
    else:
        rows, cams = all_checks(a.root)
        write_csv(a.out / "validation_n1.csv", rows)
        write_csv(a.out / "cameras.csv", cams)
    for r in rows:
        print(f"{r['verdict']:>15}  {r['check']}: {r['measured']}  [{r['expected']}]")
    sys.exit(any(r["verdict"] == "FAIL" for r in rows))


if __name__ == "__main__":
    main()
