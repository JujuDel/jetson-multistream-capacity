"""Over-current events of the board (counters oc1 to oc3 of tegrastats) in every recorded repetition (stdlib, host).
Written AFTER the decoding session, to describe one invalid run. It changes no verdict.   python3 -m bench.oc_events

  <out>   repetitions that have the counters, repetitions where one moved, and for each of these (N-stream runs only) the moment
          of the event and the slowest inference of the window. The counters are read every 0.1 s: an event is known to be between
          two samples, and "at the same moment" means no better than that.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import statistics
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
COUNTERS = ("oc1_event_cnt", "oc2_event_cnt", "oc3_event_cnt")


def rows(p: Path) -> list[dict]:
    with gzip.open(p, "rt") as f:
        return list(csv.DictReader(f))


def moved(rep: dict) -> list[str]:
    """Counters that moved in the idle or measurement window of a repetition."""
    w = [rep["power"][k].get("oc_event_cnt_delta", {}) for k in ("idle_stats", "run_stats")]
    return [c for c in COUNTERS if any(d.get(c) for d in w)]


def describe(rep: dict, power: list[dict], frames: list[dict], counter: str) -> dict:
    """Times in s after the start of the window. The inference of a frame ends at `synced`."""
    w = rep["worker"]
    start, seen = w["window_start_unix"], [r for r in power if r[counter]]
    i = next(i for i, r in enumerate(seen) if i and int(r[counter]) > int(seen[i - 1][counter]))
    inside = [f for f in frames if f["infer_ms"] and 0 <= float(f["due_us"]) / 1e6 - w["warmup_s"] < w["window_s"]]
    slow = sorted(inside, key=lambda f: -float(f["infer_ms"]))
    ms = [float(f["infer_ms"]) for f in slow]
    return {"counter": counter, "last_sample_before_s": round(float(seen[i - 1]["t"]) - start, 2), "first_sample_after_s": round(float(seen[i]["t"]) - start, 2),
            "vdd_in_w": round(int(seen[i]["VDD_IN_mW"]) / 1e3, 2), "frames_in_window": len(inside), "infer_median_ms": round(statistics.median(ms), 3),
            "slowest_infer_ms": round(ms[0], 3), "second_slowest_infer_ms": round(ms[1], 3), "slowest_infer_ends_s": round(float(slow[0]["synced_us"]) / 1e6 - w["warmup_s"], 2),
            "slowest_infer_camera": int(slow[0]["cam"]), "latency_of_that_frame_ms": round((float(slow[0]["done_us"]) - float(slow[0]["due_us"])) / 1e3, 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("results/v2/row_6/oc_events.json"))
    a = ap.parse_args()
    n, events = 0, []
    for p in sorted((REPO / a.root).rglob("rep?.json")):
        r = json.loads(p.read_text())
        if "oc_event_cnt_delta" not in r.get("power", {}).get("run_stats", {}):
            continue
        n += 1
        for c in moved(r):
            e = {"source": str(p.relative_to(REPO)), "served": r["worker"].get("served"), "counter": c}
            if r["worker"].get("kind") == "nstream" and r["power"]["run_stats"]["oc_event_cnt_delta"].get(c):
                e |= describe(r, rows(p.with_suffix(".power.csv.gz")), rows(p.with_suffix(".frames.csv.gz")), c)
            events.append(e)
    out = {"repetitions_with_counters": n, "repetitions_with_an_event": len({e["source"] for e in events}), "events": events}
    (REPO / a.out).write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {a.out}: {len(events)} event(s) in {n} repetitions")
    for e in events:
        print(e)


if __name__ == "__main__":
    main()
