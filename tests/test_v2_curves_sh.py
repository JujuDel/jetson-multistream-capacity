"""Control flow of scripts/v2_curves.sh: the real script in a throwaway git repository, with a fake bench.run and a fake
docker. Nothing is measured.   python3 -m unittest tests.test_v2_curves_sh   (or scripts/test_nstream.sh)
"""

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

FAKE_RUN = '''
import json, sys, time
a = sys.argv
get = lambda k: a[a.index(k) + 1]
key = get("--tag") + "/" + get("--first-rep")
open("calls.log", "a").write(json.dumps([key, get("--reps"), a[a.index("--tag") + 2:]]) + "\\n")
plan = json.load(open("plan.json"))
rc = plan.get(key, plan.get("*", 0))
if rc == "hang":
    open("containers", "w").write("deadbeef\\n")
    time.sleep(60)
if rc == "clocks lost":
    open("clocks", "w").write("off")
    rc = 1
sys.exit(rc)
'''
FAKE_SYSINFO = '''
def clocks_snapshot(): return {"jetson_clocks": {"inferred_active": open("clocks").read() == "on"}}
def nvpmodel(): return {"mode": "25W"}
'''
FAKE_STEP1 = 'import json, sys\nopen("gate.log", "a").write(" ".join(sys.argv[1:]) + "\\n")\nsys.exit(json.load(open("plan.json")).get("gate", 0))\n'
FAKE_DOCKER = '#!/bin/sh\ncase "$1" in ps) cat containers 2>/dev/null;; stop) echo "$@" >> stopped.log; rm -f containers;; esac\nexit 0\n'


class Night(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.d)
        files = {"bench/run.py": FAKE_RUN, "bench/sysinfo.py": FAKE_SYSINFO, "bench/v2_step1.py": FAKE_STEP1,
                 "docs/v2_protocol.md": "protocol\n", "bin/docker": FAKE_DOCKER, "clocks": "on", ".gitignore": "__pycache__\n",
                 "data/engines/rfdetr-nano_b1_op17_fp16_trt10.16.engine": "", "results/v2/step1/detections_ref.json": "{}",
                 "scripts/v2_curves.sh": (REPO / "scripts/v2_curves.sh").read_text()}
        for name, text in files.items():
            (self.d / name).parent.mkdir(parents=True, exist_ok=True)
            (self.d / name).write_text(text)
        for f in ("bin/docker", "scripts/v2_curves.sh"):
            (self.d / f).chmod(0o755)
        git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
        for c in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "x"]):
            subprocess.run([*git, *c], cwd=self.d, check=True)

    def go(self, plan: dict) -> tuple[int, str, list]:
        (self.d / "plan.json").write_text(json.dumps(plan))
        env = {**os.environ, "PATH": f"{self.d}/bin:{os.environ['PATH']}", "V2_CURVES_LIMIT_S": "3"}
        p = subprocess.run(["scripts/v2_curves.sh"], cwd=self.d, env=env, capture_output=True, text=True, timeout=100)
        calls = self.d / "calls.log"
        return p.returncode, p.stdout + p.stderr, [json.loads(x) for x in calls.read_text().splitlines()] if calls.exists() else []

    def test_full_night_with_invalid_and_lost_repetitions(self):
        rc, out, calls = self.go({"serial_n3_sync/1": 3, "overlap_n8_random/2": 3, "overlap_n8_random_retry/2": 3})
        self.assertEqual(rc, 0, out[-2000:])
        keys = [c[0] for c in calls]
        want = ["n1_closed/0"]
        for mode in ("serial", "overlap"):
            for ph in ("sync", "random"):
                for n in range(1, 9):
                    for rep in range(3):
                        want.append(f"{mode}_n{n}_{ph}/{rep}")
                        if want[-1] in ("serial_n3_sync/1", "overlap_n8_random/2"):  # again once, never twice
                            want.append(f"{mode}_n{n}_{ph}_retry/{rep}")
        self.assertEqual(keys, want)
        self.assertEqual(calls[0][1:], ["3", ["--n", "1", "--mode", "serial", "--source", "closed"]])
        self.assertEqual(calls[-1][1:], ["1", ["--n", "8", "--mode", "overlap", "--phases", "random"]])
        self.assertIn("DONE: 96 repetitions, 2 retried, 1 without a valid result: overlap_n8_random/rep2", out)
        self.assertIn(subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=self.d, text=True).strip(), out)
        self.assertRegex(out, r"protocol sha256 [0-9a-f]{64}")

    def test_uncommitted_or_new_file_is_refused(self):
        for f in ("bench/run.py", "docs/new.md", "scripts/new.sh"):
            old = (self.d / f).read_text() if (self.d / f).exists() else None
            (self.d / f).write_text("changed")
            rc, out, calls = self.go({})
            self.assertEqual((rc, calls), (1, []))
            self.assertIn("REFUSED", out)
            self.assertFalse((self.d / "results/v2/curves").exists())
            (self.d / f).write_text(old) if old is not None else (self.d / f).unlink()

    def test_closed_loop_out_of_tolerance_stops_the_night(self):
        rc, out, calls = self.go({"gate": 1})
        self.assertEqual((rc, len(calls)), (1, 1))
        self.assertIn("does not reproduce v1: STOP", out)

    def test_closed_loop_invalid_once_is_retried_and_the_retry_is_checked(self):
        rc, _, calls = self.go({"n1_closed/0": 3, "gate": 1})
        self.assertEqual([c[0] for c in calls], ["n1_closed/0", "n1_closed_retry/0"])
        self.assertIn("--closed-tag n1_closed_retry", (self.d / "gate.log").read_text())

    def test_hang_is_cut_its_container_stopped_and_the_night_goes_on(self):
        rc, out, calls = self.go({"serial_n1_sync/0": "hang", "serial_n1_sync/2": "clocks lost"})
        self.assertEqual([c[0] for c in calls][1:5], ["serial_n1_sync/0", "serial_n1_sync_retry/0", "serial_n1_sync/1", "serial_n1_sync/2"])
        self.assertIn("(time limit)", out)
        self.assertIn("deadbeef", (self.d / "stopped.log").read_text())
        self.assertEqual((rc, len(calls)), (1, 5))  # jetson_clocks lost: stop, no retry
        self.assertIn("lost: STOP", out)

    def test_a_container_of_somebody_else_is_never_stopped(self):
        (self.d / "containers").write_text("cafe\n")
        rc, out, calls = self.go({})
        self.assertEqual((rc, calls), (1, []))
        self.assertFalse((self.d / "stopped.log").exists())

    def test_three_crashes_in_a_row_stop_the_night(self):
        rc, out, calls = self.go({"*": 1, "n1_closed/0": 0})
        self.assertEqual((rc, len(calls)), (1, 7))
        self.assertIn("3 crashed repetitions in a row: STOP", out)


if __name__ == "__main__":
    unittest.main()
