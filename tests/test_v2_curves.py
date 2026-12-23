"""bench/v2_curves.py on a simulated night whose answer is known: exact periodic arrivals and constant service times, taken
from the v1 numbers behind the predictions. Measured must then equal predicted. No GPU.
"""

import csv
import gzip
import json
import random
import re
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "docs")]
from bench import v2_curves as vc  # noqa: E402
from bench.arrivals import NS, phases_ns, schedule  # noqa: E402
from bench.nstream_stats import COLS, analyze  # noqa: E402
from bench.worker_nstream import write_frames  # noqa: E402
from render_v2 import bounds, predicted_ms  # noqa: E402

B = bounds()
WARM, DUR = 2, 12  # shorter than the real runs: the simulated ones have no noise


def simulate(mode: str, n: int, phases: str, seed: int, post_ms=1.2, extra_gap_ms=0.0, gpu_ms=None) -> list[dict]:
    copy, launch, gpu = 0.75, 3.2, gpu_ms or B["gpu_ms"]
    service = 1000 / B["ips"]["serial"] if mode == "serial" else None
    rows, free, deadline = [], 0.0, (WARM + DUR + 1) * 1000
    for f in schedule(phases_ns(n, phases, seed), WARM + DUR + 1):
        due = f.due / 1e6
        r = dict.fromkeys(COLS) | {"cam": f.cam, "k": f.k, "img": 0, "due_ns": f.due, "emit_ns": f.due}
        rows.append(r)
        idle_from = free
        if mode == "serial":
            start = max(due, free)
            if start >= deadline:
                continue
            end = start + service - post_ms
            free = end + post_ms
        else:  # the GPU is the only queue; copy and launch are hidden behind the previous frame when there is one
            start = max(due + B["cpu_ms"] - post_ms, free + extra_gap_ms)
            if start >= deadline:
                continue
            end = free = start + gpu
        ns = lambda ms: round(ms * 1e6)  # noqa: E731
        take = ns(max(due, start - copy - launch)) if mode == "overlap" else ns(start)
        r |= {"take_ns": take, "copied_ns": take + ns(copy), "launched_ns": take + ns(copy + launch), "synced_ns": max(ns(end), take + ns(copy + launch)),
              "pre_ms": B["b"]["fp16"]["pre_p50_ms"], "infer_ms": B["b"]["fp16"]["infer_p50_ms"], "d2h_ms": 0.0,
              "gpu_gap_ms": max(0.0, start - idle_from), "cpu_submit_ns": ns(copy + launch), "cpu_wait_ns": ns(4), "cpu_post_ns": ns(post_ms),
              "n_dets": 0, "crc": 0}
        r["done_ns"] = r["synced_ns"] + ns(post_ms)
    return rows


def write_rep(root: Path, mode, n, phases, rep, valid=True, retry=False, **kw) -> None:
    rows = simulate(mode, n, phases, rep, **kw)
    w0, w1 = WARM * NS, (WARM + DUR) * NS
    w = {"n_cameras": n, "mode": mode, "phases": phases, "warmup_s": WARM, "window_s": float(DUR), "process_rss_mb": {"growth": 0.0},
         "generator": {"lateness_p99_ms": 0.0}, "valid": {"generator_on_time": valid, "ok": valid}, **analyze(rows, n, w0, w1, w1 + NS, DUR * 15)}
    power = {"run_stats": {"gr3d_pct": {"mean": 50.0}, "cpu_core_mean_pct": [1.0] * 6},
             "rails": {"VDD_IN": {"run_energy_J": 100.0, "run_mean_mW": 2000.0, "idle_mean_mW": 1000.0}}}
    d = root / f"20260101-{len(list(root.iterdir())):06d}_25W_jc_fp16_nstream_{mode}_n{n}_{phases}{'_retry' if retry else ''}"
    d.mkdir()
    (d / f"rep{rep}.json").write_text(json.dumps({"rep": rep, "worker": w, "power": power, "checks": {"nstream_run_valid": valid}}))
    (d / "run.json").write_text(json.dumps({"reps": [f"rep{rep}.json"]}))
    write_frames(d / f"rep{rep}.frames.csv.gz", rows, 0)


class KnownNight(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        root = Path(tmp.name)
        for mode in ("serial", "overlap"):
            for phases in ("sync", "random"):
                for n in range(1, 9):
                    for rep in range(3):
                        if (mode, phases, n, rep) == ("overlap", "random", 2, 1):
                            write_rep(root, mode, n, phases, rep, valid=False)  # invalid twice: no verdict
                            write_rep(root, mode, n, phases, rep, valid=False, retry=True)
                        elif (mode, phases, n, rep) == ("serial", "sync", 3, 0):
                            write_rep(root, mode, n, phases, rep, valid=False)
                            write_rep(root, mode, n, phases, rep, retry=True)
                        else:
                            write_rep(root, mode, n, phases, rep)
        cls.reps = vc.load([root])
        pts = vc.points(cls.reps)
        cls.pts = {k: pts[k] for k in sorted(pts)}

    def test_every_repetition_is_kept_and_the_valid_retry_is_used(self):
        self.assertEqual((len(self.reps), sum(not r["valid"] for r in self.reps)), (98, 3))
        self.assertTrue(next(r for r in self.pts["serial", "sync", 3] if r["rep"] == 0)["retry"])
        self.assertEqual(vc.verdict(self.pts["serial", "sync", 3]), "served")
        self.assertIn("no verdict", vc.verdict(self.pts["overlap", "random", 2]))

    def test_measured_equals_predicted(self):
        rows = vc.prediction_rows(self.pts, B)
        checked = 0
        for r in rows:
            if r["difference_ms"] != "":
                # in series the protocol multiplies the E2E p50, the simulation uses the throughput: 0.05 ms per frame
                self.assertLess(abs(r["difference_ms"]), 0.5, r)
                checked += 1
            if r["served_as_predicted"] != "":
                self.assertTrue(r["served_as_predicted"], r)
        self.assertEqual(checked, 3 * (5 + 5 + 6))  # serial sync and random up to 5, overlap sync up to 6
        self.assertTrue(all(r["predicted_ms"] == "none in the protocol" for r in rows if (r["mode"], r["phases"]) == ("overlap", "random")))

    def test_breaks_and_missing_verdict(self):
        b = {(r["mode"], r["phases"]): r for r in vc.break_rows(self.pts, B)}
        for k, r in b.items():
            n = 6 if k[0] == "serial" else 7
            self.assertEqual((r["predicted_first_failing_n"], r["measured_first_failing_n"], r["largest_served_n_below_it"]), (n, n, n - 1), k)
        self.assertEqual(b["overlap", "random"]["n_without_verdict"], "2")

    def test_contention_threshold(self):
        self.assertTrue(all(r["above_10_pct"] == "none" for r in vc.contention_rows(self.pts)))
        slow = {k: [r | {"post_p50_ms": r["post_p50_ms"] * 1.2} if k[0] == "overlap" else r for r in v] for k, v in self.pts.items()}
        self.assertTrue(all(r["above_10_pct"] == "post" for r in vc.contention_rows(slow)))

    def test_slots(self):
        for r in vc.slot_rows(self.pts):
            if r["mode"] == "overlap":
                # not exactly 0: a frame can arrive just before the stream becomes free
                self.assertLess(r["avoidable_idle_pct_worst_rep"], 0.1, r)
                self.assertTrue(r["below_2_pct"])
        with tempfile.TemporaryDirectory() as d:  # 0.5 ms lost between frames that were waiting: about 4 % of the window
            write_rep(Path(d), "overlap", 7, "sync", 0, extra_gap_ms=0.5)
            s = vc.slot_rows(vc.points(vc.load([Path(d)])))[0]
        self.assertFalse(s["below_2_pct"])
        self.assertAlmostEqual(s["avoidable_idle_pct_worst_rep"], 100 * 0.5 / (B["gpu_ms"] + 0.5), delta=0.6)

    def test_energy_counts_the_frames_processed_in_the_window(self):
        r = self.pts["serial", "sync", 8][0]
        self.assertAlmostEqual(r["mj_per_img"], 100_000 / r["frames_processed_in_window"])
        self.assertAlmostEqual(r["frames_processed_in_window"], DUR * B["ips"]["serial"], delta=2)

    def test_tables_and_figure_are_written(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "f.svg"
            vc.figure(self.pts, B, p)
            svg = p.read_text()
        self.assertEqual(svg.count("<title>"), 5 + 6)  # one marker per served N
        self.assertIn("limit, 100 ms", svg)
        y = [114.0, 133.0]  # rows of the marks above the plot: first N predicted to fail, 6 in series and 7 in overlap
        rings = re.findall(r'<circle cx="([\d.]+)" cy="([\d.]+)" r="8.5"[^>]*stroke="(#\w+)"', svg)
        x = lambda n: f"{62 + (n - 0.5) * (860 - 62 - 170) / 8:.1f}"  # noqa: E731
        self.assertEqual([(cx, c) for cx, cy, c in rings if float(cy) in y], [(x(6), vc.COLOR["serial"]), (x(7), vc.COLOR["overlap"])])
        rows = [vc.curve_row(k, v) for k, v in self.pts.items()]
        self.assertEqual(len(rows), 32)
        self.assertEqual(next(r for r in rows if (r["mode"], r["phases"], r["n"]) == ("serial", "sync", 8))["worst_p99_ms_rep0"], "infinite")


if __name__ == "__main__":
    unittest.main()
