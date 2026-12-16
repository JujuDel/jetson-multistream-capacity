# jetson-multistream-capacity

How many real-time detection camera streams can a Jetson Orin Nano Super 8 GB serve under a service-level
objective (e.g. 15 fps per camera, p99 < 100 ms), and where is the bottleneck?

**Status**

- **v1, one stream: done.** RF-DETR Nano, FP32 (TF32) / FP16 / INT8 (Q/DQ, rest FP16): latency (GPU-only and end to
  end, per stage), energy per image, COCO val2017 mAP. **v1 does not measure several streams yet.**
- **v2, N streams and the capacity curve: not started.**

Design note: **[docs/v1_single_stream.md](docs/v1_single_stream.md)** (results, reasoning, limits, how to reproduce).

Model: RF-DETR (Roboflow, Apache-2.0), Nano variant. Platform: JetPack 7.2.2, TensorRT 10.16 in a pinned container,
25 W power mode.

## Layout

| folder | content |
|---|---|
| `docker/` | container definition: pinned base image, Python lock file, `run.sh` (runs as the calling user, never root) |
| `export/` | ONNX export, INT8 calibration and Q/DQ quantization, TensorRT engine builds, numerical diagnostics |
| `bench/` | measurement harness: latency, stage breakdown, power, system metadata, per-layer profiles |
| `eval/` | COCO mAP, cross-check against the published RF-DETR figure, INT8 ablation summary |
| `scripts/` | drivers for the long runs (single-stream matrix + mAP, INT8 ablation and bisection, control runs) |
| `docs/` | the design note, generated from `v1_single_stream.md.in` and `results/` by `render_v1.py` |
| `results/` | raw CSV/JSON outputs: every number in the note comes from here |
| `data/` | datasets, models, engines (git-ignored, recreated by the reproduction steps) |

## Benchmark harness (`bench/`)

Host-side orchestrator (host `python3`, stdlib only) + workers that run in the container.

| file | role |
|---|---|
| `bench/run.py` | one (engine, kind) configuration, N reps: metadata, idle window, worker, tegrastats join, `results/bench/<run_id>/` |
| `bench/worker_trtexec.py` | GPU-only latency: `trtexec --useCudaGraph --noDataTransfers`, per-query times from `--exportTimes` |
| `bench/worker_e2e.py` | end-to-end latency, stage breakdown (copy / pre / infer / d2h / post) |
| `bench/tegrastats.py` | tegrastats sampler (100 ms), energy integration, mJ/image total and incremental vs idle |
| `bench/sysinfo.py` | JetPack/L4T, kernel, nvpmodel, jetson_clocks (inferred without root), clocks, temperatures, versions, image identity |
| `bench/summarize.py` | `results/bench/summary.csv` (per run, median of reps) and `summary_reps.csv` |
| `bench/run_matrix.sh` | FP32 / FP16 / INT8 (Q/DQ, rest FP16) x trtexec / e2e in one power mode |
| `bench/compare_runs.py` | control runs vs reference runs, relative deltas against a threshold |
| `bench/profile_layers.py`, `bench/profile_compare.py` | per-layer TensorRT profiles, FP16 vs INT8 comparison |
| `bench/preprocess_variants.py` | micro-benchmark of GPU preprocessing variants |
| `bench/check_image_lock.py` | checks the measurement image against the Python lock file |

End-to-end bounds: **decoded RGB uint8 image in host memory -> detections (boxes, scores, labels) as numpy arrays
in host memory**. Decode, capture, display and transport are excluded. Preprocessing runs on the GPU and matches
rfdetr `make_infer_image` (checked: max abs diff recorded in every e2e result). One stream, one image in flight.

Each repetition: idle window (default 30 s, no container) -> warmup (10 s) -> steady state >= 60 s and >= 1000
images. Power: VDD_IN (total), VDD_CPU_GPU_CV, VDD_SOC; mJ/image = rail energy over the steady window / images;
incremental = (run mean - idle mean) x window / images. Temperatures at window start/end are recorded.

Safeguards: the power mode and the jetson_clocks state are asserted (`--expect-mode`, `--expect-clocks`), never
changed by the tool; a run refuses to start while another container runs; the image id is recorded at the start
and end of every repetition.

```bash
python3 -m bench.run --kind e2e --engine data/engines/rfdetr-nano_b1_op17_fp16_trt10.16.engine \
    --expect-mode 25W --expect-clocks on
mkdir -p logs && tmux new -d -s bench 'bench/run_matrix.sh 25W on 2>&1 | tee logs/bench_25W.log'
```

Full reproduction (image build, data, export, calibration, engines, every run, rendering of the note):
[section 7 of the note](docs/v1_single_stream.md#7-how-to-reproduce).

## License and credits

- Code in this repository: Apache License 2.0 (`LICENSE`).
- **RF-DETR** (Roboflow, Apache-2.0, <https://github.com/roboflow/rf-detr>): model architecture, pretrained
  weights and export code used through the `rfdetr` package. The weights are downloaded by `rfdetr` at export time
  and are not redistributed here; no ONNX model or TensorRT engine is versioned.
- **COCO 2017** (Lin et al., "Microsoft COCO: Common Objects in Context", ECCV 2014, <https://cocodataset.org>):
  val2017 for accuracy and latency inputs, 500 train2017 images for INT8 calibration. Annotations are CC BY 4.0;
  images belong to their Flickr authors under their own licenses. No COCO image or annotation file is versioned:
  `results/calib/` lists only image ids, file names and SHA-256 hashes, and `export/fetch_calib.py` downloads them
  from the COCO site.
