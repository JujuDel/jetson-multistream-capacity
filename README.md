# jetson-multistream-capacity

How many real-time detection camera streams can a Jetson Orin Nano Super serve under an SLO
(e.g. 15 fps per camera, p99 < 100 ms), and where is the bottleneck?

Model: RF-DETR (Roboflow, Apache-2.0), Nano variant first.

Status: single stream, reliable measurements (steps 1-4 done).

## Layout
- `docker/`  container definition (pinned base image + Python deps)
- `export/`  ONNX export and TensorRT engine builds (FP32/TF32, FP16, INT8)
- `bench/`   measurement harness (metadata, latency, power)
- `results/` raw CSV/JSON outputs — every number in the write-up comes from here
- `data/`    datasets, models, engines (git-ignored)

## Benchmark harness (`bench/`)

Host-side orchestrator (host `python3`, stdlib only) + workers that run in the container.

| file | role |
|---|---|
| `bench/run.py` | one (engine, kind) config, N reps: metadata, idle window, worker, tegrastats join, `results/bench/<run_id>/` |
| `bench/worker_trtexec.py` | GPU-only latency: `trtexec --useCudaGraph --noDataTransfers`, per-query times from `--exportTimes` |
| `bench/worker_e2e.py` | end-to-end latency, stage breakdown (copy / pre / infer / d2h / post) |
| `bench/tegrastats.py` | tegrastats sampler (100 ms), energy integration, mJ/image total and incremental vs idle |
| `bench/sysinfo.py` | JetPack/L4T, kernel, nvpmodel, jetson_clocks (inferred without root), GPU/EMC/CPU clocks, temps, versions |
| `bench/summarize.py` | `results/bench/summary.csv` (per run, median of reps) and `summary_reps.csv` |
| `bench/run_matrix.sh` | FP32/FP16/INT8 x trtexec/e2e in one power mode |

End-to-end bounds: **decoded RGB uint8 image in host memory -> detections (boxes, scores, labels) as numpy arrays
in host memory**. Decode, capture, display and transport are excluded. Preprocessing runs on the GPU and matches
rfdetr `make_infer_image` (checked: max abs diff recorded in every e2e result). One stream, one image in flight.

Each repetition: idle window (default 30 s, no container) -> warmup (10 s) -> steady state >= 60 s and >= 1000
images. Power: VDD_IN (total), VDD_CPU_GPU_CV, VDD_SOC; mJ/image = rail energy over the steady window / images;
incremental = (run mean - idle mean) x window / images. Temperatures at window start/end are recorded.
The power mode is asserted (`--expect-mode`), never changed by the tool.

```bash
python3 -m bench.run --kind e2e --engine data/engines/rfdetr-nano_b1_op17_fp16_trt10.16.engine --expect-mode 25W
tmux -L jmc new -d -s bench 'bench/run_matrix.sh 25W 2>&1 | tee logs/bench_25W.log'
```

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
