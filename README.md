# jetson-multistream-capacity

How many real-time detection camera streams can a Jetson Orin Nano Super serve under an SLO
(e.g. 15 fps per camera, p99 < 100 ms), and where is the bottleneck?

Model: RF-DETR (Roboflow, Apache-2.0), Nano variant first.

Status: step 1 — single stream, reliable measurements.

## Layout
- `docker/`  container definition (pinned base image + Python deps)
- `export/`  ONNX export and TensorRT engine builds (FP32/TF32, FP16, INT8)
- `bench/`   measurement harness (metadata, latency, power)
- `results/` raw CSV/JSON outputs — every number in the write-up comes from here
- `data/`    datasets, models, engines (git-ignored)
