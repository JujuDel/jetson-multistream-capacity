"""bench/v2_configs.py on simulated runs whose answer is known: choice of A16, predictions, reading of the saturation. No GPU."""

import csv
import gzip
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "docs"), str(REPO / "tests")]
from bench import v2_configs as vx  # noqa: E402
from render_v2 import bounds, revised  # noqa: E402
from test_v2_curves import DUR, WARM, write_rep  # noqa: E402

R = revised(bounds()["b"])
MS = {c: R["ms"] - s for c, s in R["saving"].items()}  # time per frame behind the revised predictions
OPTIONS = {v: k for k, v in vx.CONFIGS.items()}


def write_config(root: Path, cfg: str, n: int, phases="sync", rep=0, long_=False, retry=False, **kw) -> None:
    write_rep(root, "overlap", n, phases, rep, retry=retry, gpu_ms=kw.pop("gpu_ms", MS[cfg]), **kw)
    d = max(root.iterdir(), key=lambda p: p.name)
    p = d / f"rep{rep}.json"
    r = json.loads(p.read_text())
    r["worker"] |= {"pre": OPTIONS[cfg][0], "cuda_graph": {"captured": "x"} if OPTIONS[cfg][1] else None, "n_slots": 2, "window_start_unix": 1e9}
    r["power"]["run_stats"] |= {"temp_start_C": {"tj_C": 50.0}, "temp_max_C": {"tj_C": 60.0}}
    p.write_text(json.dumps(r))
    with gzip.open(d / f"rep{rep}.power.csv.gz", "wt") as f:  # one sample per second, tj = 50 C + 1 C per minute of the window
        f.write("t,VDD_IN_mW,gpu_hz,tj_C\n" + "".join(f"{1e9 + s},2000,918000000,{50 + s / 60}\n" for s in range(-WARM, DUR)))
    d.rename(root / f"{d.name.split('_nstream_')[0]}_nstream_{cfg}_n{n}_{phases}{'_10min' if long_ else ''}{'_retry' if retry else ''}")


def rep(cfg: str, n: int, served=True, occupied=90.0, valid=True, k=0, p99=60.0) -> dict:
    return {"config": cfg, "phases": "sync", "n": n, "rep": k, "valid": valid, "served": served, "stream_occupied_pct": occupied,
            "worst_p99_ms": p99 if served else None, **dict.fromkeys(("pre_p50_ms", "infer_p50_ms", "launch_p50_ms", "t1_cpu_pct", "gr3d_pct"), 1.0)}


def night(table: dict) -> dict:
    """{cfg: {n: (served, occupied)}} -> points."""
    return vx.points([rep(c, n, s, o, k=k) for c, t in table.items() for n, (s, o) in t.items() for k in range(3)])


class Choice(unittest.TestCase):
    def test_largest_n_wins(self):
        t = {"fr": {6: (1, 80), 7: (1, 93), 8: (0, 100)}, "graph": {6: (1, 77), 7: (1, 90), 8: (0, 100)},
             "fr_graph": {6: (1, 71), 7: (1, 83), 8: (1, 95), 9: (0, 100)}}
        self.assertEqual(vx.choose(night(t)), ("fr_graph", 8))

    def test_equal_n_the_lowest_load_wins(self):
        t = {"fr": {6: (1, 80), 7: (1, 93)}, "graph": {6: (1, 99), 7: (1, 90)}, "fr_graph": {6: (1, 1), 7: (1, 92), 8: (0, 100)}}
        self.assertEqual(vx.choose(night(t)), ("graph", 7))

    def test_n_served_above_a_failure_does_not_count(self):
        t = {"fr": {6: (1, 80), 7: (0, 100), 8: (1, 95)}, "graph": {6: (0, 100), 7: (1, 90)}}
        self.assertEqual(vx.choose(night(t)), ("fr", 6))

    def test_no_verdict_counts_as_not_served(self):
        pts = night({"graph": {6: (1, 77), 7: (1, 90), 8: (1, 97)}})
        pts["graph", "sync", 8] = pts["graph", "sync", 8][:2]
        self.assertEqual(vx.choose(pts), ("graph", 7))

    def test_one_failing_repetition_fails_n_and_random_phases_are_ignored(self):
        pts = night({"graph": {6: (1, 77), 7: (1, 90)}})
        pts["graph", "sync", 7][1] = rep("graph", 7, served=False)
        pts["graph", "random", 7] = [rep("graph", 7, k=k) for k in range(3)]
        self.assertEqual(vx.choose(pts), ("graph", 6))

    def test_nothing_served_or_base_only(self):
        self.assertIsNone(vx.choose(night({"graph": {6: (0, 100)}})))
        self.assertIsNone(vx.choose(night({"base": {6: (1, 80)}})))

    def test_invalid_run_is_replaced_by_its_retry(self):
        reps = [rep("graph", 6, k=k) for k in (0, 1)] + [rep("graph", 6, served=False, valid=False, k=2), rep("graph", 6, k=2)]
        self.assertEqual(vx.choose(vx.points(reps)), ("graph", 6))


class Saturation(unittest.TestCase):
    def pts(self, base: dict, fr: dict) -> dict:
        return vx.points([rep(c, n, p is not None, k=k, p99=p) for c, t in (("base", base), ("fr", fr)) for n, v in t.items() for k, p in enumerate(v)])

    def test_n8_served_confirms(self):
        c = vx.saturation(self.pts({6: [60] * 3, 7: [69] * 3, 8: [None] * 3}, {6: [61] * 3, 7: [70] * 3, 8: [75] * 3}))[1]
        self.assertTrue(c.startswith("confirmed: GPU or shared memory (N = 8"), c)

    def test_lower_p99_needs_every_repetition_at_both_n(self):
        base = {6: [59.8, 59.7, 59.7], 7: [69.4, 69.3, 69.3], 8: [None] * 3}
        self.assertIn("p99 lower", vx.saturation(self.pts(base, {6: [55, 56, 57], 7: [65, 65, 69.2], 8: [None] * 3}))[1])
        self.assertEqual(vx.saturation(self.pts(base, {6: [55, 56, 57], 7: [65, 65, 69.35], 8: [None] * 3}))[1], "not confirmed")

    def test_without_float_resize_nothing_is_concluded(self):
        self.assertIn("not tested", vx.saturation(self.pts({6: [60] * 3, 7: [69] * 3, 8: [None] * 3}, {}))[1])


class SimulatedNight(unittest.TestCase):
    """The simulation uses the time per frame of the revised predictions: each verdict must be the one of A15."""

    def test_tables_choice_and_ten_minutes(self):
        with tempfile.TemporaryDirectory(dir=REPO / "logs") as d:  # inside the repository: sources are relative paths
            root = Path(d) / "night"
            root.mkdir()
            for cfg in ("fr", "graph", "fr_graph"):
                for n in vx.planned(cfg):
                    for k in range(3):
                        write_config(root, cfg, n, rep=k)
            write_config(root, "fr", 6, rep=1, retry=True)
            write_config(root, "fr_graph", 8, long_=True)
            write_config(root, "fr_graph", 9, long_=True)
            run = lambda *a: subprocess.run([sys.executable, "-m", "bench.v2_configs", "--root", str(root), *a], cwd=REPO, capture_output=True, text=True)  # noqa: E731
            self.assertEqual(run("--choose").stdout, "fr_graph 8\n")
            self.assertEqual([run("--held", "fr_graph", n).returncode for n in ("8", "9", "7")], [0, 1, 1])
            out = Path(d) / "out"
            p = run("--out", str(out.relative_to(REPO)))
            self.assertEqual(p.returncode, 0, p.stderr)
            read = lambda f: list(csv.DictReader((out / f).open()))  # noqa: E731
            pred = [r for r in read("predictions.csv") if r["config"] != "overlap"]
            self.assertEqual({r["verdict_as_revised"] for r in pred}, {"True"})
            self.assertEqual({(r["config"], r["n"]) for r in pred if r["measured_verdict"] == "not served"},
                             {("overlap + float_resize", "8"), ("overlap + CUDA graph", "8"), ("overlap + both", "9")})
            ten = read("ten_minutes.csv")
            self.assertEqual([(r["n"], r["held"]) for r in ten], [("8", "True"), ("9", "False")])
            self.assertLess(abs(float(ten[0]["slope_ms_per_min"])), 0.5)
            minutes = {n: [r for r in read("ten_minutes_by_minute.csv") if r["n"] == n] for n in ("8", "9")}
            self.assertEqual({n: len(v) for n, v in minutes.items()}, dict.fromkeys(("8", "9"), 1))  # a window shorter than a minute
            self.assertEqual([minutes[r["n"]][-1]["backlog_at_end"] for r in ten], [r["backlog_end"] for r in ten])
            self.assertAlmostEqual(float(minutes["8"][0]["tj_mean_C"]), 50 + (DUR - 1) / 120, delta=0.01)
            cap = read("capacity.csv")  # the runs that are not served, and only them
            self.assertEqual({(r["config"], r["n"]) for r in cap}, {("overlap + float_resize", "8"), ("overlap + CUDA graph", "8"), ("overlap + both", "9")})
            self.assertTrue(all(abs(float(r["ms_per_img"]) - MS[{v: k for k, v in vx.NAMES.items()}[r["config"]]]) < 0.02 for r in cap))

    def test_a_run_that_is_not_what_its_name_says_is_refused(self):
        with tempfile.TemporaryDirectory(dir=REPO / "logs") as d:
            write_config(Path(d), "graph", 6)
            run = next(Path(d).iterdir())
            run.rename(run.with_name(run.name.replace("_graph_", "_fr_")))
            with self.assertRaisesRegex(SystemExit, "not what its name says"):
                vx.load(Path(d))


if __name__ == "__main__":
    unittest.main()
