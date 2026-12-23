"""Control flow of scripts/v2_configs.sh: the real script in a throwaway git repository, with a fake bench.run, a fake chooser
and a fake docker. Nothing is measured.   python3 -m unittest tests.test_v2_configs_sh   (or scripts/test_nstream.sh)
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tests"))
from test_v2_curves_sh import FAKE_DOCKER, FAKE_RUN, FAKE_STEP1, FAKE_SYSINFO  # noqa: E402

FAKE_CONFIGS = '''
import json, sys
a, plan = sys.argv[1:], json.load(open("plan.json"))
open("gate.log", "a").write(" ".join(a) + "\\n")
if "--gate-graph" in a: sys.exit(plan.get("gate_graph", 0))
if "--choose" in a: print(plan.get("choose", "fr_graph 8"))
if "--held" in a: sys.exit(int(a[a.index("--held") + 2]) not in plan.get("held", [8]))
'''
V1, FR = "results/v2/step1/detections_ref.json", "results/v2/float_resize/detections_ref.json"
OPT = {"base": ["--ref", V1], "fr": ["--ref", FR, "--pre", "float_resize"], "graph": ["--ref", V1, "--cuda-graph"],
       "fr_graph": ["--ref", FR, "--pre", "float_resize", "--cuda-graph"]}


def sixty_s(*cfgs: str) -> list[str]:
    return [f"{c}_n{n}_{ph}/{r}" for ph in ("sync", "random") for c in cfgs for n in range(6, 10 if c == "fr_graph" else 9) for r in range(3)]


CLOSED, BASE = ["n1_closed/0", "graph_n1_closed/0"], ["base_n6_sync_10min/0", "base_n7_sync_10min/0"]


class Night(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.d)
        files = {"bench/run.py": FAKE_RUN, "bench/sysinfo.py": FAKE_SYSINFO, "bench/v2_step1.py": FAKE_STEP1, "bench/v2_configs.py": FAKE_CONFIGS,
                 "docs/v2_protocol.md": "protocol\n", "bin/docker": FAKE_DOCKER, "docker/run.sh": "", "clocks": "on", ".gitignore": "__pycache__\n",
                 "data/engines/rfdetr-nano_b1_op17_fp16_trt10.16.engine": "", V1: "{}", FR: "{}",
                 "results/v2/float_resize/acceptance_ap.json": '{"accepted": true}', "scripts/v2_configs.sh": (REPO / "scripts/v2_configs.sh").read_text()}
        for name, text in files.items():
            (self.d / name).parent.mkdir(parents=True, exist_ok=True)
            (self.d / name).write_text(text)
        for f in ("bin/docker", "scripts/v2_configs.sh"):
            (self.d / f).chmod(0o755)
        self.commit()

    def commit(self):
        git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
        for c in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "x"]):
            subprocess.run([*git, *c], cwd=self.d, check=True)

    def go(self, plan: dict) -> tuple[int, str, list]:
        (self.d / "plan.json").write_text(json.dumps(plan))
        env = {**os.environ, "PATH": f"{self.d}/bin:{os.environ['PATH']}", "V2_CONFIGS_LIMIT_S": "3"}
        p = subprocess.run(["scripts/v2_configs.sh"], cwd=self.d, env=env, capture_output=True, text=True, timeout=100)
        calls = self.d / "calls.log"
        return p.returncode, p.stdout + p.stderr, [json.loads(x) for x in calls.read_text().splitlines()] if calls.exists() else []

    def test_full_night(self):
        rc, out, calls = self.go({"graph_n7_sync/1": 3})
        self.assertEqual(rc, 0, out[-2000:])
        want = [*CLOSED, *BASE, *sixty_s("fr", "graph", "fr_graph"), "fr_graph_n8_sync_10min/0", "fr_graph_n9_sync_10min/0"]
        i = want.index("graph_n7_sync/1")
        self.assertEqual([c[0] for c in calls], want[:i + 1] + ["graph_n7_sync_retry/1"] + want[i + 1:])
        by = {c[0]: c for c in calls}
        self.assertEqual(by["n1_closed/0"][1:], ["3", [*OPT["base"], "--n", "1", "--mode", "serial", "--source", "closed"]])
        self.assertEqual(by["graph_n1_closed/0"][1:], ["3", [*OPT["graph"], "--n", "1", "--mode", "serial", "--source", "closed"]])
        for cfg, n, ph in (("fr", 6, "sync"), ("graph", 8, "random"), ("fr_graph", 9, "random")):
            self.assertEqual(by[f"{cfg}_n{n}_{ph}/2"][1:], ["1", [*OPT[cfg], "--n", str(n), "--mode", "overlap", "--phases", ph]])
        for cfg, n in (("base", 6), ("base", 7), ("fr_graph", 8), ("fr_graph", 9)):
            self.assertEqual(by[f"{cfg}_n{n}_sync_10min/0"][1:],
                             ["1", [*OPT[cfg], "--n", str(n), "--mode", "overlap", "--phases", "sync", "--duration-s", "600"]])
        self.assertIn("DONE: 60 runs of 60 s, 1 retried, 0 without a valid result: none", out)
        self.assertRegex(out, r"protocol sha256 [0-9a-f]{64}; configurations: fr graph fr_graph")

    def test_cuda_graph_refused_leaves_float_resize_alone(self):
        rc, out, calls = self.go({"gate_graph": 1, "choose": "fr 7", "held": [7]})
        self.assertEqual([c[0] for c in calls], [*CLOSED, *BASE, *sixty_s("fr"), "fr_n7_sync_10min/0", "fr_n8_sync_10min/0"])
        self.assertEqual(rc, 0)
        self.assertIn("CUDA graph refused (A14): configurations left: fr", out)

    def test_cuda_graph_invalid_twice_is_refused_too(self):
        _, _, calls = self.go({"graph_n1_closed/0": 3, "graph_n1_closed_retry/0": 1, "choose": "fr 7", "held": [7]})
        self.assertEqual([c[0] for c in calls][:4], [*CLOSED, "graph_n1_closed_retry/0", BASE[0]])
        self.assertFalse(any("graph_n6" in c[0] for c in calls))

    def test_float_resize_refused_leaves_the_cuda_graph_then_nothing(self):
        (self.d / "results/v2/float_resize/acceptance_ap.json").write_text('{"accepted": false}')
        (self.d / FR).unlink()
        self.commit()
        _, _, calls = self.go({"choose": "graph 7", "held": [7]})
        self.assertEqual([c[0] for c in calls], [*CLOSED, *BASE, *sixty_s("graph"), "graph_n7_sync_10min/0", "graph_n8_sync_10min/0"])
        (self.d / "calls.log").unlink()
        rc, out, calls = self.go({"gate_graph": 1})
        self.assertEqual((rc, [c[0] for c in calls]), (0, [*CLOSED, *BASE]))
        self.assertIn("configurations left: none", out)

    def test_n_that_does_not_hold_ten_minutes_goes_down(self):
        _, out, calls = self.go({"held": [6]})
        self.assertEqual([c[0] for c in calls][-4:], [f"fr_graph_n{n}_sync_10min/0" for n in (8, 9, 7, 6)])
        self.assertIn("N=7 did not hold for 10 minutes: N=6", out)

    def test_nothing_served_no_last_runs(self):
        rc, out, calls = self.go({"choose": "none"})
        self.assertEqual((rc, calls[-1][0]), (0, "fr_graph_n9_random/2"))
        self.assertIn("no configuration to run for 10 minutes", out)

    def test_base_closed_loop_out_of_tolerance_stops(self):
        rc, out, calls = self.go({"gate": 1})
        self.assertEqual((rc, len(calls)), (1, 1))
        self.assertIn("STOP", out)

    def test_hang_then_clocks_lost(self):
        rc, out, calls = self.go({"base_n6_sync_10min/0": "hang", "fr_n6_sync/0": "clocks lost"})
        self.assertEqual([c[0] for c in calls], [*CLOSED, BASE[0], "base_n6_sync_10min_retry/0", BASE[1], "fr_n6_sync/0"])
        self.assertIn("deadbeef", (self.d / "stopped.log").read_text())
        self.assertEqual(rc, 1)
        self.assertIn("lost: STOP", out)

    def test_uncommitted_change_or_missing_verdict_is_refused(self):
        (self.d / "docker/run.sh").write_text("changed")
        rc, out, calls = self.go({})
        self.assertEqual((rc, calls, "REFUSED" in out), (1, [], True))
        (self.d / "results/v2/float_resize/acceptance_ap.json").unlink()
        self.assertEqual(self.go({})[0], 1)
        self.assertFalse((self.d / "results/v2/configs").exists())

    def test_three_crashes_in_a_row_stop_the_night(self):
        rc, out, calls = self.go({"*": 1, **dict.fromkeys(["n1_closed/0", "graph_n1_closed/0"], 0)})
        self.assertEqual((rc, len(calls)), (1, 8))
        self.assertIn("3 crashed runs in a row: STOP", out)


if __name__ == "__main__":
    unittest.main()
