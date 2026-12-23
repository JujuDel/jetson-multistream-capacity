"""Control flow of scripts/v2_decode.sh: the real script in a throwaway git repository, with a fake bench.run, decoder, gate and
docker. Nothing is measured.   python3 -m unittest tests.test_v2_decode_sh   (or scripts/test_nstream.sh)"""

import hashlib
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

FAKE_HELD = 'import json, sys\na = sys.argv\nsys.exit(a[a.index("--held") + 1] in json.load(open("plan.json")).get("broken", []))\n'
FAKE_DECODER = 'import json, sys\nsys.exit(json.load(open("plan.json")).get("decoder", 0))\n'
FR = ["--ref", "results/v2/float_resize/detections_ref.json", "--pre", "float_resize", "--cuda-graph", "--mode", "overlap"]
V1 = ["--ref", "results/v2/step1/detections_ref.json", "--mode", "serial"]
PAIRS = [f"fr_graph_n8_sync_{x}/{r}" for r in range(3) for x in ("nodec", "dec")]
LONG8, LONG7, SERIAL5, SERIAL4 = "fr_graph_n8_sync_dec_10min/0", "fr_graph_n7_sync_dec_10min/0", "serial_n5_sync_10min/0", "serial_n4_sync_10min/0"


class Session(unittest.TestCase):
    def setUp(self):
        self.d = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.d)
        clip = b"clip"
        files = {"bench/run.py": FAKE_RUN, "bench/sysinfo.py": FAKE_SYSINFO, "bench/v2_step1.py": FAKE_STEP1, "bench/v2_decode.py": FAKE_HELD, "bench/decode_load.py": FAKE_DECODER,
                 "docs/v2_protocol.md": "protocol\n", "bin/docker": FAKE_DOCKER, "docker/run.sh": "", "clocks": "on", ".gitignore": "__pycache__\ndata/decode/\n",
                 "data/engines/rfdetr-nano_b1_op17_fp16_trt10.16.engine": "", V1[1]: "{}", FR[1]: "{}", "data/decode/c.h265": clip.decode(),
                 "results/v2/decode/clip.json": json.dumps({"clip": "data/decode/c.h265", "sha256": hashlib.sha256(clip).hexdigest()}),
                 "scripts/v2_decode.sh": (REPO / "scripts/v2_decode.sh").read_text()}
        for name, text in files.items():
            (self.d / name).parent.mkdir(parents=True, exist_ok=True)
            (self.d / name).write_text(text)
        for f in ("bin/docker", "scripts/v2_decode.sh"):
            (self.d / f).chmod(0o755)
        git = ["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid"]
        for c in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "x"]):
            subprocess.run([*git, *c], cwd=self.d, check=True)

    def go(self, plan: dict) -> tuple[int, str, list, dict]:
        (self.d / "plan.json").write_text(json.dumps(plan))
        env = {**os.environ, "PATH": f"{self.d}/bin:{os.environ['PATH']}", "V2_DECODE_LIMIT_S": "3"}
        p = subprocess.run(["scripts/v2_decode.sh"], cwd=self.d, env=env, capture_output=True, text=True, timeout=100)
        f = self.d / "calls.log"
        calls = [json.loads(x) for x in f.read_text().splitlines()] if f.exists() else []
        return p.returncode, p.stdout + p.stderr, [c[0] for c in calls], {c[0]: c[1:] for c in calls}

    def test_full_session(self):
        rc, out, calls, by = self.go({"fr_graph_n8_sync_dec/1": 3})
        i = PAIRS.index("fr_graph_n8_sync_dec/1") + 1
        self.assertEqual((rc, calls), (0, ["n1_closed/0", *PAIRS[:i], "fr_graph_n8_sync_dec_retry/1", *PAIRS[i:], LONG8, SERIAL5]), out[-1500:])
        self.assertEqual(by["n1_closed/0"], ["3", [*V1, "--n", "1", "--source", "closed"]])
        self.assertEqual(by["fr_graph_n8_sync_nodec/2"], ["1", [*FR, "--n", "8", "--phases", "sync"]])
        self.assertEqual(by["fr_graph_n8_sync_dec/2"], ["1", [*FR, "--n", "8", "--phases", "sync", "--decode-streams", "8"]])
        self.assertEqual(by[LONG8], ["1", [*FR, "--n", "8", "--phases", "sync", "--duration-s", "600", "--decode-streams", "8"]])
        self.assertEqual(by[SERIAL5], ["1", [*V1, "--n", "5", "--phases", "sync", "--duration-s", "600"]])
        self.assertIn("DONE: 1 retried, 0 without a valid result: none", out)
        self.assertRegex(out, r"protocol sha256 [0-9a-f]{64}; niceness \d+")

    def test_n8_that_does_not_hold_gives_n7_with_7_streams_and_no_further(self):
        _, out, calls, by = self.go({"broken": [x.split("/")[0] for x in (LONG8, LONG7, SERIAL5)]})
        self.assertEqual(calls[7:], [LONG8, LONG7, SERIAL5, SERIAL4])
        self.assertEqual(by[LONG7][1][-2:], ["--decode-streams", "7"])
        self.assertIn("in series, N=4 holds", out)

    def test_decoder_or_closed_loop_failing_stops(self):
        self.assertEqual(self.go({"decoder": 1})[::2], (1, []))
        rc, out, calls, _ = self.go({"gate": 1})
        self.assertEqual((rc, calls), (1, ["n1_closed/0"]))
        self.assertIn("does not reproduce v1: STOP", out)

    def test_hang_then_clocks_lost(self):
        rc, out, calls, _ = self.go({PAIRS[0]: "hang", PAIRS[1]: "clocks lost"})
        self.assertEqual((rc, calls), (1, ["n1_closed/0", PAIRS[0], "fr_graph_n8_sync_nodec_retry/0", PAIRS[1]]))
        self.assertIn("deadbeef", (self.d / "stopped.log").read_text())
        self.assertIn("lost: STOP", out)

    def test_three_crashes_in_a_row_stop(self):
        rc, out, calls, _ = self.go({"*": 1, "n1_closed/0": 0})
        self.assertEqual((rc, len(calls)), (1, 7))
        self.assertIn("3 crashed runs in a row: STOP", out)

    def test_dirty_tree_or_another_clip_is_refused(self):
        (self.d / "data/decode/c.h265").write_text("other")
        rc, out, calls, _ = self.go({})
        self.assertEqual((rc, calls), (1, []))
        self.assertIn("the clip is missing or is not the one", out)
        (self.d / "docker/run.sh").write_text("changed")
        self.assertIn("uncommitted changes", self.go({})[1])
        self.assertEqual([p.name for p in (self.d / "results/v2/decode").iterdir()], ["clip.json"])


if __name__ == "__main__":
    unittest.main()
