#!/usr/bin/env python3
"""Make the H.265 clip of the decoding test (host: GStreamer x265enc, Pillow, numpy). Software encoding: this board has no
hardware encoder. Run it before the session, never during a measurement.   python3 scripts/make_decode_clip.py

Content: the 16 COCO val2017 images of the study at 1920x1080, one after the other, 30 frames each. In every image the view
zooms in from 1.15 to 1.25 and moves by 6.3 x 2.7 pixels per frame, and sensor noise (standard deviation 2 grey levels) is
drawn again for each frame. Fractions of a pixel, zoom and noise matter: a shift by whole pixels is predicted perfectly, and
the frames between two IDR frames are then almost empty (first version of the clip, results/v2/decode/first_clip/).

One image = one closed GOP of 2 s that starts with an IDR frame and its headers: the clip loops, and a stream can start at any
image. The clip stays in data/ (git-ignored, not published); its settings, size, hash and the size of each frame go to
results/v2/decode/clip.json.
"""

import glob
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

import gi
import numpy as np
from PIL import Image, ImageOps

gi.require_version("Gst", "1.0")
from gi.repository import Gst  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
IMAGES, N_IMAGES, W, H, FPS, GOP = "data/coco/val2017_dl/val2017/*.jpg", 16, 1920, 1080, 15, 30
ZOOM, PAN_PX, NOISE_SD, SEED = (1.15, 1.25), (6.3, 2.7), 2.0, 0
KBPS = 4000  # assumption: a common setting for a 1080p camera in H.265
PRESET, OPTIONS = "superfast", f"bframes=0:repeat-headers=1:open-gop=0:scenecut=0:vbv-maxrate={KBPS}:vbv-bufsize={KBPS}"
CLIP, RECORD = Path("data/decode/coco16_moving_1080p15.h265"), Path("results/v2/decode/clip.json")


def views(path: str, noise: np.ndarray, rng: np.random.Generator):
    """The 30 frames of one image. The view stays inside the image: 29 x 6.3 px and 29 x 2.7 px are less than the margin at zoom 1.15."""
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB").resize((W, H), Image.BILINEAR)
    for i in range(GOP):
        k = 1 / (ZOOM[0] + (ZOOM[1] - ZOOM[0]) * i / (GOP - 1))
        v = np.asarray(im.transform((W, H), Image.Transform.AFFINE, (k, 0, i * PAN_PX[0], 0, k, i * PAN_PX[1]), Image.BICUBIC), dtype=np.int16)
        y, x = rng.integers(0, noise.shape[0] - H), rng.integers(0, noise.shape[1] - W)
        yield np.clip(v + noise[y:y + H, x:x + W, None], 0, 255).astype(np.uint8)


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
    rng = np.random.default_rng(SEED)
    noise = np.rint(rng.normal(0, NOISE_SD, (H + 512, W + 512))).astype(np.int16)  # each frame takes a random part of it
    src, t0, k = p.get_by_name("src"), time.time(), 0
    for path in paths:
        for v in views(path, noise, rng):
            b = Gst.Buffer.new_wrapped(v.tobytes())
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
    q = lambda v: {"min": min(v), "median": round(statistics.median(v)), "mean": round(statistics.fmean(v)), "max": max(v)}  # noqa: E731
    by_type = {"idr": q(sizes[::GOP]), "between_idr": q([x for i, x in enumerate(sizes) if i % GOP])}
    for f in (CLIP, RECORD):
        (REPO / f).parent.mkdir(parents=True, exist_ok=True)
    (REPO / CLIP).write_bytes(data)
    (REPO / RECORD).write_text(json.dumps({
        "clip": str(CLIP), "sha256": hashlib.sha256(data).hexdigest(), "codec": "H.265 Main, 8 bits, 4:2:0", "width": W, "height": H, "fps": FPS,
        "n_frames": k, "gop_frames": GOP, "seconds": k / FPS, "kbps_target": KBPS, "kbps_measured": round(8 * len(data) / (k / FPS) / 1000, 1),
        "encoder": f"x265enc (software), preset {PRESET}, {OPTIONS}", "gstreamer": Gst.version_string(), "content": __doc__.split("\n\n")[1].replace("\n", " "),
        "zoom": ZOOM, "pan_px_per_frame": PAN_PX, "noise_sd": NOISE_SD, "noise_seed": SEED, "frame_bytes_by_type": by_type,
        "images": [Path(x).name for x in paths], "encoding_s": round(time.time() - t0, 1), "frame_bytes": sizes}, indent=1))
    print(f"wrote {CLIP} ({len(data) / 1e6:.1f} MB, {k} frames, {8 * len(data) / (k / FPS) / 1e6:.2f} Mbit/s, {time.time() - t0:.0f} s) and {RECORD}\nbytes per frame: {by_type}")


if __name__ == "__main__":
    main()
