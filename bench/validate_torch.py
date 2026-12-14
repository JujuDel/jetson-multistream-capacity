"""Step-1 environment check: RF-DETR Nano runs on the Orin GPU with PyTorch, and how much memory it takes.

Jetson memory is unified (CPU and GPU share the same 8 GB), so we record both the torch allocator view
and the system view (/proc/meminfo MemAvailable) before and after loading / inference.
"""

import argparse
import importlib.metadata
import json
import platform
import time
from pathlib import Path

import torch
import torchvision
from PIL import Image


def meminfo_mib() -> dict:
    out = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        k, v = line.split(":", 1)
        if k in ("MemTotal", "MemAvailable", "MemFree", "Cached"):
            out[k] = int(v.split()[0]) // 1024
    return out


def snapshot(tag: str) -> dict:
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    return {
        "tag": tag,
        "proc_meminfo_mib": meminfo_mib(),
        "cuda_mem_get_info_free_mib": free // 2**20,
        "cuda_mem_get_info_total_mib": total // 2**20,
        "torch_allocated_mib": torch.cuda.memory_allocated() // 2**20,
        "torch_reserved_mib": torch.cuda.memory_reserved() // 2**20,
        "torch_max_allocated_mib": torch.cuda.max_memory_allocated() // 2**20,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="data/samples/000000039769.jpg")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--out", default="results/env/torch_validation.json")
    args = ap.parse_args()

    from rfdetr import RFDETRNano
    import rfdetr

    snaps = [snapshot("start")]
    model = RFDETRNano()
    snaps.append(snapshot("model_loaded"))

    img = Image.open(args.image).convert("RGB")
    det = model.predict(img, threshold=0.5)  # first call includes lazy init
    snaps.append(snapshot("first_predict"))

    torch.cuda.reset_peak_memory_stats()
    t = []
    for _ in range(args.iters):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        det = model.predict(img, threshold=0.5)
        torch.cuda.synchronize()
        t.append((time.perf_counter() - t0) * 1e3)
    snaps.append(snapshot(f"after_{args.iters}_predicts"))

    # Which device does the model actually live on?
    inner = getattr(getattr(model, "model", None), "model", None)
    dev = str(next(inner.parameters()).device) if inner is not None else "unknown"

    t.sort()
    res = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "rfdetr": importlib.metadata.version("rfdetr"),
        "cuda_available": torch.cuda.is_available(),
        "device_name": torch.cuda.get_device_name(0),
        "device_capability": list(torch.cuda.get_device_capability(0)),
        "arch_list": torch.cuda.get_arch_list(),
        "model_param_device": dev,
        "image": args.image,
        "detections": {
            "n": int(len(det)),
            "class_id": [int(c) for c in det.class_id],
            "confidence": [round(float(c), 4) for c in det.confidence],
            "xyxy": [[round(float(v), 1) for v in b] for b in det.xyxy],
        },
        "predict_ms_note": "rfdetr.predict() wall time incl. PIL->tensor preprocessing; informal, NOT the benchmark",
        "predict_ms_p50": round(t[len(t) // 2], 2),
        "predict_ms_min": round(t[0], 2),
        "memory": snaps,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "memory"}, indent=2))
    for s in snaps:
        print(s["tag"], "MemAvailable", s["proc_meminfo_mib"]["MemAvailable"], "MiB | torch max alloc",
              s["torch_max_allocated_mib"], "MiB | reserved", s["torch_reserved_mib"], "MiB")


if __name__ == "__main__":
    main()
