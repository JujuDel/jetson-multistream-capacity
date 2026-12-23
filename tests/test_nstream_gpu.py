"""Functional tests of the N-stream worker with the real FP16 engine (container). They check counts and detections, never
a duration: they can run with any clocks, and their timings are thrown away.
  ./docker/run.sh python3 -m unittest tests.test_nstream_gpu
"""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench import worker_nstream as wk  # noqa: E402

ENGINE = "data/engines/rfdetr-nano_b1_op17_fp16_trt10.16.engine"
REF = "results/v2/step1/detections_ref.json"
REF_FR = "results/v2/float_resize/detections_ref.json"


class SameDetectionsAsReference(unittest.TestCase):
    def go(self, *extra: str, ref: str = REF) -> dict:
        with tempfile.TemporaryDirectory() as d:
            o = wk.run(wk.parser().parse_args(["--engine", ENGINE, "--ref", ref, "--warmup-s", "1", "--duration-s", "3",
                                               "--prewarm", "20", "--out", f"{d}/r", *extra]))
        det = o["detections"]
        self.assertEqual((det["n_different"], det["images_seen"]), (0, 16), det)
        self.assertTrue(o["valid"]["detections_equal_reference"] and o["valid"]["all_frames_received"] and o["stamps_in_order"])
        print(f"{' '.join(extra)}: {det['n_checked']} frames, all equal to {ref}", flush=True)
        self.assertEqual(set(o["pipeline_threads_by_policy"]), {"normal"})  # TensorRT and CUDA threads included
        self.assertTrue(o["generator"].get("real_time", True))
        return o

    def test_closed_loop(self):
        self.go("--n", "1", "--mode", "serial", "--source", "closed")

    def test_serial(self):
        o = self.go("--n", "2", "--mode", "serial")
        self.assertEqual([c["n_processed"] for c in o["cameras"]], [45, 45])

    def test_overlap_with_two_frames_always_in_flight(self):
        o = self.go("--n", "8", "--mode", "overlap")  # overloaded on purpose: the two slots are always busy
        self.assertTrue(o["each_camera_has_all_its_frames"])

    def test_overlap_three_slots_and_a_pause(self):
        self.go("--n", "3", "--mode", "overlap", "--slots", "3", "--phases", "random", "--inject-pause-ms", "300")

    def test_float_resize_cuda_graph_and_both(self):
        """Overloaded on purpose: two frames always in flight on the same device buffers."""
        for opt, ref in ((["--pre", "float_resize"], REF_FR), (["--cuda-graph"], REF), (["--pre", "float_resize", "--cuda-graph"], REF_FR)):
            with self.subTest(opt):
                o = self.go("--n", "9", "--mode", "overlap", *opt, ref=ref)
                self.assertEqual(o["cuda_graph"], {"captured": "execute_async_v3 only", "input_address_fixed": True, "output_addresses_fixed": True}
                                 if "--cuda-graph" in opt else None)

    def test_wrong_reference_is_refused(self):
        with self.assertRaisesRegex(SystemExit, "was computed with"):
            self.go("--n", "1", "--mode", "overlap", "--pre", "float_resize")

    def test_the_check_detects_swapped_buffers(self):
        """Negative control: post-process the output of the other slot, as a buffer mix-up would."""
        from bench.slot_pipeline import SlotPipeline

        good = SlotPipeline.post
        SlotPipeline.post = lambda self, s: good(self, next((x for x in self.slots if x is not s and x.ok), s))
        try:
            with tempfile.TemporaryDirectory() as d:
                o = wk.run(wk.parser().parse_args(["--engine", ENGINE, "--ref", REF, "--n", "2", "--mode", "overlap",
                                                   "--warmup-s", "0", "--duration-s", "1", "--prewarm", "4", "--out", f"{d}/r"]))
        finally:
            SlotPipeline.post = good
        self.assertGreater(o["detections"]["n_different"], 0)
        self.assertFalse(o["valid"]["ok"])


if __name__ == "__main__":
    unittest.main()
