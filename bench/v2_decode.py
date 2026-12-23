"""Row 6, reduced (decoding next to the pipeline), and the 10-minute run in series: protocol, A24 to A26 (stdlib, host).
Reads results/ only.   python3 -m bench.v2_decode [--root <session>]

  --held <tag>    exit 0 if this 10-minute run (or its retry) is valid and served; used by scripts/v2_decode.sh
  (default)       <out>/reps.csv         the 60 s runs, without and with decoding, invalid ones included
                  <out>/comparison.csv   A24: without, with, difference, cost per frame, against A25
                  <out>/ten_minutes.csv  the 10-minute runs: verdict, drift, temperature, decoder
                  <out>/ten_minutes_by_minute.csv
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "docs")]
from bench import v2_curves as vc  # noqa: E402
from bench.v2_configs import by_minute  # noqa: E402
from bench.v2_posthoc import capacity, drift, runs  # noqa: E402
from bench.v2_step0 import write_csv  # noqa: E402

TAG = re.compile(r"_nstream_(fr_graph|serial)_n(\d+)_sync(_nodec|_dec)?(_10min)?(_retry)?$")
FPS = 15.0
med = statistics.median


def load(root: Path) -> list[dict]:
    """Every run except the closed loop, in time order. What the run recorded must agree with its folder name."""
    out = []
    for run in sorted(root.glob("*/run.json")):
        if not (m := TAG.search(run.parent.name)):
            continue
        for name in json.loads(run.read_text())["reps"]:
            r = json.loads((run.parent / name).read_text())
            w, d = r["worker"], r.get("decode")
            both = w["pre"] == "float_resize" and bool(w["cuda_graph"])
            if (w["mode"], both, w["n_cameras"], w["phases"], d["streams"] if d else 0) != (
                    "serial" if m[1] == "serial" else "overlap", m[1] == "fr_graph", int(m[2]), "sync", int(m[2]) if m[3] == "_dec" else 0):
                raise SystemExit(f"{run.parent.name}: the run is not what its name says")
            t = r["power"]["run_stats"]
            out.append(vc.load_rep(run.parent / name, bool(m[5])) | {
                "config": m[1], "decoding": bool(d), "long": bool(m[4]), "tj_start_C": t["temp_start_C"]["tj_C"], "tj_max_C": t["temp_max_C"]["tj_C"],
                "decode_streams": d["streams"] if d else 0, "decode_kept_up": d["ok"] if d else "", "frames_decoded_per_stream": " ".join(map(str, d["frames_decoded_per_stream"])) if d else "",
                "frames_due_per_stream": " ".join(map(str, d["frames_due_per_stream"])) if d else "", "decode_p99_ms": round(d["worst_decode_p99_ms"], 1) if d else "",
                "decode_max_ms": round(d["worst_decode_max_ms"], 1) if d else "", "nvdec_on_pct": d["nvdec_on_pct"] if d else ""})
    return out


def first_valid(reps: list[dict], decoding: bool) -> list[dict]:
    got: dict[int, dict] = {}
    for r in reps:
        if r["valid"] and not r["long"] and r["config"] == "fr_graph" and r["decoding"] == decoding:
            got.setdefault(r["rep"], r)
    return [got[k] for k in sorted(got)]


def comparison(reps: list[dict]) -> tuple[list[dict], str]:
    """A24. The cost per frame counts as measured only if the 3 repetitions with decoding are on the same side of the 3 without."""
    a, b = first_valid(reps, False), first_valid(reps, True)
    if len(a) != 3 or len(b) != 3:
        return [], f"no comparison: {len(a)} valid repetitions without decoding, {len(b)} with"
    budget, rows = 1000 / FPS / a[0]["n"], []
    for name, key, k in (("worst p99 (ms)", "worst_p99_ms", 1.0), ("time per frame on the GPU stream (ms)", "stream_occupied_pct", budget / 100), ("GPU stream occupied (%)", "stream_occupied_pct", 1.0),
                         ("preprocessing p50 (ms)", "pre_p50_ms", 1.0), ("inference p50 (ms)", "infer_p50_ms", 1.0), ("copy p50 (ms)", "copy_p50_ms", 1.0), ("launch p50 (ms)", "launch_p50_ms", 1.0),
                         ("post p50 (ms)", "post_p50_ms", 1.0), ("GR3D (%)", "gr3d_pct", 1.0), ("energy (mJ/image)", "mj_per_img", 1.0)):
        x, y = ([None if r[key] is None else r[key] * k for r in rs] for rs in (a, b))
        full = None not in x + y
        rows.append({"quantity": name, "without": " / ".join("infinite" if v is None else f"{v:.3f}" for v in x), "with": " / ".join("infinite" if v is None else f"{v:.3f}" for v in y),
                     "median_without": round(med(x), 3) if full else "", "median_with": round(med(y), 3) if full else "", "difference": round(med(y) - med(x), 3) if full else "",
                     "separated": (max(x) < min(y) or max(y) < min(x)) if full else ""})
    c = rows[1]
    verdict = " / ".join(vc.verdict(rs) for rs in (a, b))
    return rows, (f"N={a[0]['n']}, 60 s: {verdict} (without / with decoding); cost {c['difference']} ms per frame, "
                  f"{'measured' if c['separated'] else 'not separated from the spread of the repetitions'}")


def held(reps: list[dict], tag: str) -> bool:
    return any(r["valid"] and r["served"] and r["long"] and re.search(rf"_nstream_{re.escape(tag)}(_retry)?/", r["source"]) for r in reps)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=None, help="session folder; default: the last one of results/v2/decode")
    ap.add_argument("--out", type=Path, default=Path("results/v2/row_6"))
    ap.add_argument("--held", metavar="TAG")
    a = ap.parse_args()
    root = (REPO / a.root).resolve() if a.root else sorted((REPO / "results/v2/decode").glob("2*/"))[-1]
    reps = load(root)
    if a.held:
        sys.exit(not held(reps, a.held))
    (REPO / a.out).mkdir(parents=True, exist_ok=True)
    cols = ("config", "decoding", "n", "rep", "retry", "valid", "failed_checks", "served", "worst_p99_ms", "lost_frames", "backlog_start", "backlog_end", "stream_occupied_pct", "gr3d_pct",
            "t1_cpu_pct", "t2_cpu_pct", "copy_p50_ms", "launch_p50_ms", "post_p50_ms", "pre_p50_ms", "infer_p50_ms", "mj_per_img", "tj_start_C", "tj_max_C", "decode_streams", "decode_kept_up",
            "frames_due_per_stream", "frames_decoded_per_stream", "decode_p99_ms", "decode_max_ms", "nvdec_on_pct", "source")
    flat = lambda r: {k: "infinite" if k == "worst_p99_ms" and r[k] is None else round(r[k], 3) if isinstance(r[k], float) else r[k] for k in cols}  # noqa: E731
    if short := [r for r in reps if not r["long"]]:
        write_csv(a.out / "reps.csv", [flat(r) for r in short])
    rows, text = comparison(reps)
    if rows:
        write_csv(a.out / "comparison.csv", rows)
    by_source, ten, minutes = {r["source"]: r for r in reps if r["long"]}, [], []
    for r in runs(root, TAG):
        if s := by_source.get(r["source"]):
            d = {k: v for k, v in drift(r).items() if k.startswith(("median", "slope", "max"))} if s["lost_frames"] == 0 else {}
            ten.append({k: v for k, v in flat(s).items() if k != "source"} | {"held": s["valid"] and s["served"], "img_per_s_if_never_empty": (capacity(r) or {}).get("img_per_s", ""),
                       **{k: d.get(k, "") for k in ("median_first_third_ms", "median_last_third_ms", "slope_ms_per_min", "max_all_cameras_ms")}, "source": s["source"]})
            minutes += [m | {"config": s["config"] + (" + decoding" if s["decoding"] else "")} for m in by_minute(r, "base")]
    if ten:
        write_csv(a.out / "ten_minutes.csv", ten)
        write_csv(a.out / "ten_minutes_by_minute.csv", minutes)
    print(f"{len(short)} runs of 60 s, {sum(not r['valid'] for r in short)} invalid; {len(ten)} of 10 minutes\n{text}")
    for r in ten:
        print(f"10 minutes, {r['config']}{' + decoding' if r['decoding'] else ''}, N={r['n']}: held={r['held']} valid={r['valid']} worst p99 {r['worst_p99_ms']} ms")


if __name__ == "__main__":
    main()
