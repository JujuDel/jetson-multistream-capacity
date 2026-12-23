#!/usr/bin/env python3
"""Make the H.265 clip of the decoding test (host: GStreamer x265enc, Pillow, numpy). Software encoding: this board has no
hardware encoder. Run it before the session, never during a measurement.   python3 scripts/make_decode_clip.py

Content: the 16 COCO val2017 images of the study at 1920x1080, one after the other, 30 frames each, sliding sideways by
4 pixels per frame so that the clip has motion. One image = one closed GOP of 2 s that starts with an IDR frame and its
headers: the clip loops, and a stream can start at any image. The clip stays in data/ (git-ignored, not published); its
settings, size, hash and the size of each frame go to results/v2/decode/clip.json.
"""

import glob
import hashlib
import json
import sys
import time
from pathlib import Path

import gi
import numpy as np
from PIL import Image, ImageOps

gi.require_version("Gst", "1.0")
from gi.repository import Gst  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
IMAGES, N_IMAGES, W, H, FPS, GOP, SHIFT_PX = "data/coco/val2017_dl/val2017/*.jpg", 16, 1920, 1080, 15, 30, 4
KBPS = 4000  # assumption: a common setting for a 1080p camera in H.265
PRESET, OPTIONS = "superfast", f"bframes=0:repeat-headers=1:open-gop=0:scenecut=0:vbv-maxrate={KBPS}:vbv-bufsize={2 * KBPS}"
CLIP, RECORD = Path("data/decode/coco16_1080p15.h265"), Path("results/v2/decode/clip.json")


def main() -> None:
    Gst.init(None)
    paths = sorted(glob.glob(str(REPO / IMAGES)))[:N_IMAGES]
    if len(paths) != N_IMAGES:
        sys.exit(f"{N_IMAGES} images expected in {IMAGES}, found {len(paths)}")
    enc = f"x265enc speed-preset={PRESET} bitrate={KBPS} key-int-max={GOP} option-string={OPTIONS}"
    p = Gst.parse_launch(
        f"appsrc name=src format=time block=true max-bytes=50000000 caps=video/x-raw,format=RGB,width={W},height={H},framerate={FPS}/1 ! "
        f"videoconvert ! video/x-raw,format=I420 ! {enc} ! h265parse ! video/x-h265,stream-format=byte-stream,alignment=au ! "
        "fakesink name=sink sync=false signal-handoffs=true")
    aus: list[tuple[bytes, bool]] = []
    p.get_by_name("sink").connect("handoff", lambda _s, b, _p: aus.append((b.extract_dup(0, b.get_size()), not b.has_flags(Gst.BufferFlags.DELTA_UNIT))))
    p.set_state(Gst.State.PLAYING)
    src, t0, k = p.get_by_name("src"), time.time(), 0
    for path in paths:
        im = np.asarray(ImageOps.exif_transpose(Image.open(path)).convert("RGB").resize((W, H), Image.BILINEAR))
        for i in range(GOP):
            b = Gst.Buffer.new_wrapped(np.roll(im, i * SHIFT_PX, axis=1).tobytes())
            b.pts, b.duration = k * Gst.SECOND // FPS, Gst.SECOND // FPS
            src.emit("push-buffer", b)
            k += 1
    src.emit("end-of-stream")
    m = p.get_bus().timed_pop_filtered(600 * Gst.SECOND, Gst.MessageType.EOS | Gst.MessageType.ERROR)
    p.set_state(Gst.State.NULL)
    if m is None or m.type == Gst.MessageType.ERROR:
        sys.exit(f"encoding failed: {m and m.parse_error()}")
    idr = [i for i, (_, key) in enumerate(aus) if key]
    if len(aus) != k or idr != list(range(0, k, GOP)):
        sys.exit(f"{len(aus)} frames for {k} sent, IDR at {idr[:5]}...: not the expected structure")
    data, sizes = b"".join(a for a, _ in aus), [len(a) for a, _ in aus]
    for f in (CLIP, RECORD):
        (REPO / f).parent.mkdir(parents=True, exist_ok=True)
    (REPO / CLIP).write_bytes(data)
    (REPO / RECORD).write_text(json.dumps({
        "clip": str(CLIP), "sha256": hashlib.sha256(data).hexdigest(), "codec": "H.265 Main, 8 bits, 4:2:0", "width": W, "height": H, "fps": FPS,
        "n_frames": k, "gop_frames": GOP, "seconds": k / FPS, "kbps_target": KBPS, "kbps_measured": round(8 * len(data) / (k / FPS) / 1000, 1),
        "encoder": f"x265enc (software), preset {PRESET}, {OPTIONS}", "gstreamer": Gst.version_string(), "content": __doc__.split("\n\n")[1].replace("\n", " "),
        "images": [Path(x).name for x in paths], "encoding_s": round(time.time() - t0, 1), "frame_bytes": sizes}, indent=1))
    print(f"wrote {CLIP} ({len(data) / 1e6:.1f} MB, {k} frames, {8 * len(data) / (k / FPS) / 1e6:.2f} Mbit/s, {time.time() - t0:.0f} s) and {RECORD}")


if __name__ == "__main__":
    main()
