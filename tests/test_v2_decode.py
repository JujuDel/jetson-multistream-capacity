"""Decoding next to the pipeline (bench/decode_load.py) and its analysis (bench/v2_decode.py): simulated cases whose answer is
known, then the real decoder for a few seconds if the clip is there. No GPU.   python3 -m unittest tests.test_v2_decode"""

import csv
import gzip
import json
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "docs"), str(REPO / "tests")]
from bench import decode_load as dl, v2_decode as vd  # noqa: E402
from bench.arrivals import NS  # noqa: E402
from test_v2_curves import DUR, WARM, write_rep  # noqa: E402

WIN = (1000.0 + 5, 1000.0 + 17)  # unix; the decoder starts at 1000


def write_decode(prefix: Path, delay_ms=lambda c, k: 10.0, counter=lambda t: 1000 * t, n=2, s=20, errors=()) -> None:
    """delay_ms -> None: this frame never comes out."""
    with gzip.open(f"{prefix}.decode.csv.gz", "wt", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stream", "k", "due_us", "fed_us", "done_us"])
        for c in range(n):
            for k in range(s * 15):
                due, d = k * 1_000_000 // 15, delay_ms(c, k)
                w.writerow([c, k, due, due + 100, "" if d is None else round(due + 1000 * d)])
    Path(f"{prefix}.decode.json").write_text(json.dumps({
        "streams": n, "fps": 15, "clip": "x", "clip_sha256": "x", "kbps_per_stream": 1.0, "cores": [0], "nice": 0, "errors": list(errors), "t0_ns": 0, "unix_minus_mono": 1000.0,
        "cpu_pct_of_one_core": 1.0, "nvdec_samples": [{"t_ns": t * NS, "active_ms": counter(t), "hz": 524_800_000} for t in range(s + 2)]}))


class Report(unittest.TestCase):
    def failed(self, **kw) -> set:
        with tempfile.TemporaryDirectory() as d:
            write_decode(Path(d) / "rep0", **kw)
            r = dl.report(Path(d) / "rep0", WIN)
            self.assertEqual(r["ok"], not [k for k, v in r["checks"].items() if not v])
            self.assertEqual(r["frames_due_per_stream"], [180, 180])
            return {k for k, v in r["checks"].items() if not v}

    def test_a_decoder_on_time_passes(self):
        self.assertEqual(self.failed(), set())

    def test_a_slow_stream_fails(self):  # 5 % too slow: the queue grows, all the frames still come out
        self.assertEqual(self.failed(delay_ms=lambda c, k: 10 + (k * 1000 / 15 * 0.05 if c else 0)), {"no_queue_growth_above_1"})

    def test_a_late_but_stable_decoder_passes(self):
        self.assertEqual(self.failed(delay_ms=lambda c, k: 90.0), set())

    def test_one_lost_frame_in_a_short_run_fails(self):  # 180 frames: 99.9 % tolerates none
        self.assertIn("all_streams_999_per_1000_decoded", self.failed(delay_ms=lambda c, k: None if (c, k) == (1, 100) else 10.0))
        self.assertEqual(self.failed(delay_ms=lambda c, k: None if k == 10 else 10.0) & {"all_streams_999_per_1000_decoded"}, set())  # before the window

    def test_nvdec_that_stands_still_fails(self):
        self.assertEqual(self.failed(counter=lambda t: 1000 * min(t, 9)), {"nvdec_used_every_second"})

    def test_a_decoder_that_stopped_before_the_end_fails(self):
        with tempfile.TemporaryDirectory() as d:
            write_decode(Path(d) / "rep0", s=14)  # the window ends at 17 s
            self.assertFalse(dl.report(Path(d) / "rep0", WIN)["checks"]["nvdec_used_every_second"])

    def test_a_decoder_error_fails(self):
        self.assertEqual(self.failed(errors=["stream 0: x"]), {"no_decoder_error"})


def write_run(root: Path, cfg: str, n: int, rep=0, dec=None, long_=False, retry=False, valid=True, gpu_ms=7.75, streams=None) -> None:
    """dec: None (no suffix), False (_nodec) or True (_dec)."""
    write_rep(root, "serial" if cfg == "serial" else "overlap", n, "sync", rep, valid=valid, retry=retry, gpu_ms=gpu_ms)
    d = max(root.iterdir(), key=lambda p: p.name)
    p = d / f"rep{rep}.json"
    r = json.loads(p.read_text())
    both = cfg == "fr_graph"
    r["worker"] |= {"pre": "float_resize" if both else "v1", "cuda_graph": {"captured": "x"} if both else None, "n_slots": 2, "window_start_unix": 1e9}
    r["power"]["run_stats"] |= {"temp_start_C": {"tj_C": 50.0}, "temp_max_C": {"tj_C": 60.0}}
    if dec:
        r["decode"] = {"streams": streams or n, "ok": True, "frames_decoded_per_stream": [1], "frames_due_per_stream": [1], "worst_decode_p99_ms": 1.0, "worst_decode_max_ms": 2.0, "nvdec_on_pct": 100.0}
    p.write_text(json.dumps(r))
    with gzip.open(d / f"rep{rep}.power.csv.gz", "wt") as f:
        f.write("t,VDD_IN_mW,gpu_hz,tj_C\n" + "".join(f"{1e9 + s},2000,918000000,50\n" for s in range(-WARM, DUR)))
    d.rename(root / f"{d.name.split('_nstream_')[0]}_nstream_{cfg}_n{n}_sync{'' if dec is None else '_dec' if dec else '_nodec'}{'_10min' if long_ else ''}{'_retry' if retry else ''}")


class Analysis(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory(dir=REPO / "logs")  # inside the repository: sources are relative paths
        self.addCleanup(t.cleanup)
        self.root = Path(t.name) / "session"
        self.root.mkdir()

    def pairs(self, without: list[float], with_: list[float]) -> tuple:
        for k, (a, b) in enumerate(zip(without, with_)):
            write_run(self.root, "fr_graph", 8, k, False, gpu_ms=a)
            write_run(self.root, "fr_graph", 8, k, True, gpu_ms=b)
        return vd.comparison(vd.load(self.root))

    def test_known_p99_increase_is_found(self):
        rows, text = self.pairs([7.75] * 3, [7.85, 7.86, 7.87])
        p99 = rows[0]
        self.assertAlmostEqual(p99["difference"], 8 * 0.11, delta=0.02)  # 8 frames, 0.11 ms each
        self.assertTrue(p99["separated"])
        self.assertIn("N=8, 60 s: served / served", text)

    def test_overlapping_repetitions_are_not_separated(self):
        self.assertFalse(self.pairs([7.75, 7.80, 7.76], [7.78, 7.79, 7.81])[0][0]["separated"])

    def test_n8_broken_by_decoding(self):
        rows, text = self.pairs([7.75] * 3, [10.0] * 3)
        self.assertIn("served / not served", text)
        self.assertEqual(rows[0]["difference"], "")

    def test_a_missing_repetition_gives_no_comparison_and_a_retry_replaces_it(self):
        write_run(self.root, "fr_graph", 8, 0, True, valid=False)
        for k in (0, 1, 2):
            write_run(self.root, "fr_graph", 8, k, False)
        for k in (1, 2):
            write_run(self.root, "fr_graph", 8, k, True)
        self.assertEqual(vd.comparison(vd.load(self.root))[0], [])
        write_run(self.root, "fr_graph", 8, 0, True, retry=True)
        self.assertEqual(len(vd.comparison(vd.load(self.root))[0]), 10)

    def test_ten_minutes_and_tables(self):
        self.pairs([7.75] * 3, [7.8] * 3)
        write_run(self.root, "fr_graph", 8, 0, True, long_=True, gpu_ms=8.6)
        write_run(self.root, "fr_graph", 7, 0, True, long_=True)
        write_run(self.root, "serial", 5, 0, None, long_=True, valid=False)
        write_run(self.root, "serial", 5, 0, None, long_=True, retry=True)
        run = lambda *a: subprocess.run([sys.executable, "-m", "bench.v2_decode", "--root", str(self.root), *a], cwd=REPO, capture_output=True, text=True)  # noqa: E731
        self.assertEqual([run("--held", t).returncode for t in ("fr_graph_n8_sync_dec_10min", "fr_graph_n7_sync_dec_10min", "serial_n5_sync_10min", "serial_n4_sync_10min")], [1, 0, 0, 1])
        out = self.root.parent / "out"
        p = run("--out", str(out.relative_to(REPO)))
        self.assertEqual(p.returncode, 0, p.stderr)
        ten = list(csv.DictReader((out / "ten_minutes.csv").read_text().splitlines()))
        self.assertEqual([(r["config"], r["n"], r["decode_streams"], r["held"]) for r in ten],
                         [("fr_graph", "8", "8", "False"), ("fr_graph", "7", "7", "True"), ("serial", "5", "0", "False"), ("serial", "5", "0", "True")])
        self.assertTrue(all((out / f).exists() for f in ("reps.csv", "comparison.csv", "ten_minutes_by_minute.csv")))

    def test_a_run_that_is_not_what_its_name_says_is_refused(self):
        write_run(self.root, "fr_graph", 8, 0, True, streams=7)
        with self.assertRaisesRegex(SystemExit, "not what its name says"):
            vd.load(self.root)


@unittest.skipUnless((REPO / "data/decode/coco16_moving_1080p15.h265").exists(), "no clip: scripts/make_decode_clip.py")
class Decoder(unittest.TestCase):
    def test_live_streams_through_nvdec(self):
        with tempfile.TemporaryDirectory(dir=REPO / "logs") as d:
            before = dl.nvdec_state()["active_ms"]
            p = subprocess.Popen([sys.executable, "bench/decode_load.py", "--streams", "3", "--out", f"{d}/rep0"], cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            self.assertIn("ready\n", iter(p.stdout.readline, ""))
            a = time.time()
            time.sleep(4)
            b = time.time()
            p.send_signal(signal.SIGTERM)
            p.stdout.read()
            self.assertEqual(p.wait(timeout=20), 0)
            r = dl.report(Path(d) / "rep0", (a, b))
            self.assertTrue(r["ok"], r)
            self.assertEqual(r["frames_decoded_per_stream"], r["frames_due_per_stream"])
            self.assertIn(r["frames_due_per_stream"][0], (59, 60, 61))
            self.assertGreater(dl.nvdec_state()["active_ms"] - before, 4000)


if __name__ == "__main__":
    unittest.main()
