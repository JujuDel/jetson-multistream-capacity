"""Functional tests of the v2 load generator, worker and analysis. No GPU, no torch, no performance measurement:
the pipeline is replaced by one that sleeps. Host or container.
  scripts/test_nstream.sh                   the groups in parallel, about 30 s
  python3 -m unittest tests.test_nstream    one after the other, about 80 s
"""

import argparse
import csv
import gzip
import math
import resource
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import nstream_stats as st  # noqa: E402
from bench import worker_nstream as wk  # noqa: E402
from bench.arrivals import NS, frames_per_camera, phases_ns, schedule  # noqa: E402

PERIOD = NS / 15


def go(*extra: str) -> dict:
    """One short run: 1 s of warmup, 3 s of window, 1 s of drain; copy 1 ms, GPU 8 ms, post 1 ms unless overridden."""
    with tempfile.TemporaryDirectory() as d:
        a = ["--warmup-s", "1", "--duration-s", "3", "--prewarm", "2", "--fake-ms", "1,8,1", "--out", f"{d}/r", *extra]
        o = wk.run(wk.parser().parse_args(a))
        with gzip.open(f"{d}/r.frames.csv.gz", "rt") as f:
            o["frames"] = list(csv.DictReader(f))
        return o


class Calendar(unittest.TestCase):
    def test_900_frames_per_camera_in_60_s_whatever_the_phases(self):
        self.assertEqual(frames_per_camera(60), 900)
        self.assertEqual(frames_per_camera(600), 9000)
        for mode, seed in (("sync", None), ("random", 0), ("random", 1), ("random", 2)):
            s = schedule(phases_ns(8, mode, seed), 71)
            for c in range(8):
                due = [f.due for f in s if f.cam == c]
                self.assertEqual(sum(10 * NS <= d < 70 * NS for d in due), 900, (mode, seed, c))

    def test_absolute_schedule_without_drift(self):
        ph = phases_ns(3, "random", 1)
        for f in schedule(ph, 611):
            self.assertLessEqual(abs(f.due - ph[f.cam] - f.k * PERIOD), 1)

    def test_synchronized_order_is_the_camera_number(self):
        s = schedule(phases_ns(4, "sync"), 1)
        self.assertEqual([f.cam for f in s], [0, 1, 2, 3] * 15)

    def test_phases_are_fixed_by_the_seed_and_kept_when_n_grows(self):
        self.assertEqual(phases_ns(3, "random", 2), phases_ns(8, "random", 2)[:3])
        self.assertNotEqual(phases_ns(8, "random", 1), phases_ns(8, "random", 2))
        self.assertTrue(all(0 <= p < PERIOD for p in phases_ns(8, "random", 0)))

    def test_partial_period_refused(self):
        with self.assertRaises(ValueError):
            frames_per_camera(1.01)


def frames(latency_ms, n=900, cam=0):
    """Records of one camera; latency_ms(k) -> ms, or None for a frame never processed."""
    out = []
    for k in range(n):
        due = round(k * PERIOD)
        x = latency_ms(k)
        out.append({"cam": cam, "k": k, "due_ns": due, "done_ns": None if x is None else due + round(x * 1e6)})
    return out


class Criteria(unittest.TestCase):
    W1 = 60 * NS

    def rep(self, rows, w1=W1):
        return st.camera_report(0, rows, 0, w1, w1 + NS)

    def test_served(self):
        r = self.rep(frames(lambda k: 20.0))
        self.assertTrue(r["served"])
        self.assertAlmostEqual(r["p99_ms"], 20.0)

    def test_p99_limit(self):
        self.assertFalse(self.rep(frames(lambda k: 101.0 if k % 50 == 0 else 20.0))["criteria"]["p99_below_limit"])
        self.assertTrue(self.rep(frames(lambda k: 101.0 if k % 200 == 0 else 20.0))["criteria"]["p99_below_limit"])

    def test_no_loss_tolerated_in_60_s_nine_in_10_min(self):
        self.assertFalse(self.rep(frames(lambda k: None if k == 5 else 20.0))["criteria"]["processed_999_per_1000"])
        for lost, ok in ((9, True), (10, False)):
            r = self.rep(frames(lambda k: None if k < lost else 20.0, 9000), 600 * NS)
            self.assertEqual((r["n_processed"], r["criteria"]["processed_999_per_1000"]), (9000 - lost, ok))

    def test_unprocessed_frame_is_an_infinite_latency(self):
        r = self.rep(frames(lambda k: None if k % 50 == 0 else 20.0))
        self.assertIsNone(r["p99_ms"])
        self.assertFalse(r["criteria"]["p99_below_limit"])

    def test_drain_limit_is_one_second_after_the_window(self):
        last_due = round(899 * PERIOD)
        for end, n in ((self.W1 + NS, 900), (self.W1 + NS + 1000, 899)):
            rows = frames(lambda k: 20.0)
            rows[899]["done_ns"] = end
            self.assertEqual(self.rep(rows)["n_processed"], n, (end, last_due))

    def test_inherited_backlog_is_not_growth(self):
        # 5 frames late all along: criterion 3 holds, the p99 fails, and the start of the window shows the delay
        rows = [{**r, "due_ns": r["due_ns"] - 10 * NS, "done_ns": r["done_ns"] - 10 * NS}
                for r in frames(lambda k: 5 * PERIOD / 1e6, 1050)]
        r = self.rep(rows)
        self.assertEqual((r["backlog_window_start"], r["backlog_median_first_third"], r["backlog_median_last_third"]), (5, 5, 5))
        self.assertTrue(r["criteria"]["backlog_not_growing"])
        self.assertFalse(r["served"])

    def test_no_inherited_backlog_when_a_frame_is_due_exactly_at_the_start(self):
        rows = [{**r, "due_ns": r["due_ns"] - 10 * NS, "done_ns": r["done_ns"] - 10 * NS} for r in frames(lambda k: 20.0, 1050)]
        self.assertIn(0, [r["due_ns"] for r in rows])
        self.assertEqual(self.rep(rows)["backlog_window_start"], 0)

    def test_growing_backlog(self):
        r = self.rep(frames(lambda k: 20 + k * 1.0))
        self.assertFalse(r["criteria"]["backlog_not_growing"])

    def test_backlog_median_is_time_weighted(self):
        self.assertEqual(st.backlog_median([0, 10], [6, 12], 0, 20), 0)  # 1 on [0,6) and [10,12), 0 on the other 12
        self.assertEqual(st.backlog_median([0, 10], [6, 19], 0, 20), 1)

    def test_generator_thresholds(self):
        def rows(late):
            return [{"due_ns": i * 1000, "emit_ns": i * 1000 + round(x * 1e6)} for i, x in enumerate(late)]
        n = 9000
        for late, ok in (([0.1] * n, True), ([0.1] * (n - 1) + [9.0], True), ([0.1] * (n - 1) + [10.5], False),
                         ([0.1] * (n - 20) + [2.5] * 20, False), ([0.1] * (n - 100) + [0.6] * 100, False)):
            self.assertEqual(st.generator_report(rows(late), 0, n * 1000)["ok"], ok, late[-1])

    def test_percentile_with_infinities(self):
        self.assertEqual(st.pct_inf([1.0, math.inf, math.inf], 99), math.inf)
        self.assertEqual(st.pct_inf([1.0, 2.0, 3.0], 50), 2.0)


class RealProcess(unittest.TestCase):
    """Base of the groups below: the real generator process, pipe and threads around the sleeping pipeline."""

    def check_counts(self, o, n):
        self.assertEqual(o["generator"]["status"], "ok")
        self.assertEqual(o["generator"]["n_emitted"], n * 75)  # 5 s
        self.assertEqual(len(o["frames"]), n * 75)
        self.assertTrue(o["each_camera_has_all_its_frames"])
        self.assertTrue(o["stamps_in_order"])
        self.assertEqual([c["n_due"] for c in o["cameras"]], [45] * n)


class LightLoad(RealProcess):
    def test_serial_and_overlap_serve_a_light_load(self):
        for mode in ("serial", "overlap"):
            for phases in ("sync", "random"):
                with self.subTest(mode=mode, phases=phases):
                    o = go("--n", "3", "--mode", mode, "--phases", phases, "--rep", "1")
                    self.check_counts(o, 3)
                    self.assertTrue(o["served"])
                    self.assertEqual([c["n_processed"] for c in o["cameras"]], [45] * 3)

    def test_synchronized_last_camera_is_the_worst(self):
        o = go("--n", "4", "--mode", "serial")
        p50 = [c["p50_ms"] for c in o["cameras"]]
        self.assertEqual(p50, sorted(p50))
        self.assertEqual(o["worst_camera"], 3)


    def test_generator_without_real_time_priority_makes_the_run_invalid(self):
        soft, hard = resource.getrlimit(resource.RLIMIT_RTPRIO)
        resource.setrlimit(resource.RLIMIT_RTPRIO, (0, hard))
        try:
            o = go("--n", "1", "--mode", "serial")
        finally:
            resource.setrlimit(resource.RLIMIT_RTPRIO, (soft, hard))
        self.assertEqual((o["generator"]["real_time"], o["valid"]["generator_real_time"], o["valid"]["ok"]), (False, False, False))


class Overload(RealProcess):
    def test_virtual_source_has_the_same_calendar(self):
        g, v = go("--n", "2", "--mode", "serial"), go("--n", "2", "--mode", "serial", "--source", "virtual")
        key = [(f["cam"], f["k"], f["img"]) for f in g["frames"]]
        self.assertEqual(key, [(f["cam"], f["k"], f["img"]) for f in v["frames"]])
        for a, b in zip(g["frames"], v["frames"]):
            self.assertAlmostEqual(float(a["due_us"]), float(b["due_us"]), delta=0.11)

    def test_overlap_beats_serial_only_by_running_cpu_and_gpu_together(self):
        # 4 cameras = 60 img/s; 10 + 8 ms per frame: serial stops at 55 img/s, overlap at 100
        fake = ("--n", "4", "--fake-ms", "5,8,5")
        self.assertFalse(go("--mode", "serial", *fake)["cameras"][3]["criteria"]["backlog_not_growing"])
        self.assertTrue(go("--mode", "overlap", *fake)["served"])

    def test_overload_drops_nothing_and_the_drain_cuts_at_one_second(self):
        o = go("--n", "8", "--mode", "serial", "--fake-ms", "1,14,1")  # 120 img/s asked, about 60 possible
        self.check_counts(o, 8)
        self.assertFalse(o["served"])
        lost = [c["n_due"] - c["n_processed"] for c in o["cameras"]]
        self.assertEqual(lost[o["worst_camera"]], max(lost))
        self.assertGreater(o["backlog_window_start_total"], 0)  # queue inherited from the warmup, reported apart
        not_taken = [f for f in o["frames"] if f["take_us"] == ""]
        self.assertGreater(len(not_taken), 0)
        self.assertTrue(all(float(f["take_us"]) < 5e6 for f in o["frames"] if f["take_us"]))  # nothing after the drain
        late = [f for f in o["frames"] if 1e6 <= float(f["due_us"]) < 4e6 and (not f["done_us"] or float(f["done_us"]) > 5e6)]
        self.assertEqual(sum(c["n_due"] - c["n_processed"] for c in o["cameras"]), len(late))


class Faults(RealProcess):
    def test_injected_pause_shows_up_in_the_latency_of_every_waiting_frame(self):
        for mode in ("serial", "overlap"):
            with self.subTest(mode=mode):
                o = go("--n", "2", "--mode", mode, "--inject-pause-ms", "500", "--inject-at-s", "1")
                self.check_counts(o, 2)
                a, b = (1e6 * (1 + o["injected_pause"][k]) for k in ("start_s", "end_s"))
                hit = [f for f in o["frames"] if a <= float(f["due_us"]) < b]
                self.assertGreaterEqual(len(hit), 14)  # 500 ms, 2 cameras at 15 fps
                for f in hit:
                    self.assertGreaterEqual(float(f["done_us"]) - float(f["due_us"]), b - float(f["due_us"]) - 1)
                    self.assertLess(float(f["emit_us"]) - float(f["due_us"]), 10_000)  # the generator did not wait
                self.assertGreater(max(c["max_ms"] for c in o["cameras"]), 450)
                self.assertFalse(o["valid"]["ok"])  # a run with a fault can never pass for a result

    def test_null_mode_counts_every_descriptor(self):
        o = go("--n", "8", "--mode", "null")
        self.assertEqual((o["n_images"], o["generator"]["n"]), (600, 360))

    def test_no_garbage_collection_during_the_run_and_memory_recorded(self):
        import gc

        seen = []
        gc.callbacks.append(cb := lambda phase, info: seen.append(wk.now()))
        try:
            for source in ("gen", "closed"):
                seen.clear()
                o = go("--n", "1", "--mode", "serial", "--source", source)
                self.assertTrue(o["gc_disabled"])
                t0, t1 = o["window_start_unix"] - 1, o["window_end_unix"]
                off = wk.time.time_ns() - wk.now()
                self.assertEqual([t for t in seen if t0 < (t + off) / 1e9 < t1], [])
                self.assertGreater(len(seen), 0)  # the collection before T0: the probe works
                m = o["process_rss_mb"]
                self.assertGreater(min(m["window_start"], m["window_end"]), 1)
                self.assertTrue(gc.isenabled())
        finally:
            gc.callbacks.remove(cb)

    def test_generator_core_is_not_given_to_the_pipeline(self):
        o = go("--n", "1", "--mode", "null")
        self.assertEqual(o["generator"]["core"], 5)
        self.assertTrue(o["generator"]["real_time"] and o["valid"]["generator_real_time"])
        self.assertNotIn(5, o["cores"]["pipeline"])

    def test_closed_loop_window_is_never_shorter_than_asked(self):
        o = go("--n", "1", "--mode", "serial", "--source", "closed", "--fake-ms", "0,1,0")
        self.assertGreaterEqual(o["window_s"], 3.0)
        self.assertLess(o["window_s"], 3.1)
        self.assertNotIn("served", o)  # no schedule, no verdict

    def test_pipeline_error_is_not_swallowed(self):
        class Broken(wk.FakePipeline):
            def post(self, s):
                raise RuntimeError("boom")

        a = argparse.Namespace(n=1, phases="sync", rep=0, warmup_s=0, duration_s=1)
        r = wk.Runner(Broken(2, 0, 1, 0), wk.VirtualSource(a, 16), None, None)
        r.src.start()
        with self.assertRaisesRegex(RuntimeError, "boom"):
            r.overlap()


if __name__ == "__main__":
    unittest.main()
