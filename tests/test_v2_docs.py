"""The committed documents are what the generators write, and their links work. Also bench/oc_events.py on a case whose answer is
known. Reads results/ and the documents, writes nothing, no GPU.   python3 -m unittest tests.test_v2_docs"""

import re
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "docs")]
import render_v2  # noqa: E402
import render_v2_note as note  # noqa: E402
from bench import oc_events  # noqa: E402

DOCS = [REPO / p for p in ("README.md", "docs/v1_single_stream.md", "docs/v2_protocol.md", "docs/v2_capacity.md", "docker/README.md")]


def anchors(text: str) -> set[str]:
    """GitHub's rule: lower case, punctuation removed, spaces to hyphens."""
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    return {re.sub(r"[^\w\- ]", "", h.strip().lower()).replace(" ", "-") for h in re.findall(r"^#+ (.+)$", text, re.M)}


class Documents(unittest.TestCase):
    def test_the_files_on_disk_are_what_the_generators_write(self):
        self.assertEqual(render_v2.DST.read_text(), render_v2.render())
        first, second = note.render(), note.render()
        self.assertEqual(first, second)
        for p, text in first.items():
            self.assertEqual(p.read_text(), text, p)

    def test_no_placeholder_is_left(self):
        for p in DOCS:
            self.assertNotIn("{{", p.read_text(), p)

    def test_internal_links(self):
        n = 0
        for p in DOCS:
            for target in re.findall(r"\]\(([^)\s]+)\)", re.sub(r"```.*?```", "", p.read_text(), flags=re.S)):
                if target.startswith("http"):
                    continue
                path, _, anchor = target.partition("#")
                f = (p.parent / path).resolve() if path else p
                self.assertTrue(f.exists(), f"{p.name}: {target}")
                if anchor:
                    self.assertIn(anchor, anchors(f.read_text()), f"{p.name}: {target}")
                n += 1
        self.assertGreater(n, 10)

    def test_files_named_in_the_v2_note_and_the_readme_exist(self):
        for p in (REPO / "README.md", REPO / "docs/v2_capacity.md"):
            for name in re.findall(r"(?<![\w/.-])((?:bench|scripts|docs|tests|eval|export)/[\w/.-]+\.(?:py|sh|md|in|svg))", p.read_text()):
                self.assertTrue((REPO / name).exists() or (p.parent / name).exists(), f"{p.name}: {name}")

    def test_the_term_camera_is_defined(self):
        """The note defines it first. The README answers first, with "simulated" in the sentence, and defines it in the next paragraph."""
        self.assertRegex((REPO / "docs/v2_capacity.md").read_text().lower().split("camera", 1)[1][:80], "simulated source")
        readme = (REPO / "README.md").read_text()
        self.assertRegex(readme[:readme.index("camera")], r"\d+ simulated 1080p $")
        paragraphs = readme[readme.index(note.BEGIN):].split("\n\n")
        self.assertRegex(paragraphs[1], r"^\*\*\d+ simulated 1080p cameras at 15 fps, held for 10 minutes\*\*")
        self.assertRegex(paragraphs[2], r"^A \*\*camera\*\* here is a simulated source")


class OverCurrent(unittest.TestCase):
    def rep(self, delta):
        return {"power": {"idle_stats": {"oc_event_cnt_delta": {}}, "run_stats": {"oc_event_cnt_delta": delta}}, "worker": {"window_start_unix": 1010.0, "warmup_s": 10, "window_s": 20}}

    def test_moment_of_the_event_and_slowest_inference(self):
        power = [{"t": str(1005 + i / 10), "VDD_IN_mW": "18000", "oc3_event_cnt": str(int(i >= 100))} for i in range(200)]  # moves at 1015.0
        frames = [{"cam": str(k % 2), "due_us": str(k * 1e5), "synced_us": str(k * 1e5 + 7e3), "done_us": str(k * 1e5 + 9e3), "infer_ms": "6.4"} for k in range(400)]
        frames[150]["infer_ms"], frames[20]["infer_ms"], frames[390]["infer_ms"] = "6.8", "9.0", "9.0"  # 5 s after the start; before and after the window
        e = oc_events.describe(self.rep({"oc3_event_cnt": 1}), power, frames, "oc3_event_cnt")
        self.assertEqual((e["last_sample_before_s"], e["first_sample_after_s"]), (4.9, 5.0))
        self.assertEqual((e["frames_in_window"], e["slowest_infer_ms"], e["second_slowest_infer_ms"], e["slowest_infer_ends_s"], e["latency_of_that_frame_ms"]), (200, 6.8, 6.4, 5.01, 9.0))

    def test_only_a_counter_that_moved_is_reported(self):
        self.assertEqual(oc_events.moved(self.rep({"oc1_event_cnt": 0, "oc3_event_cnt": 0})), [])
        self.assertEqual(oc_events.moved(self.rep({"oc1_event_cnt": 0, "oc3_event_cnt": 2})), ["oc3_event_cnt"])


if __name__ == "__main__":
    unittest.main()
