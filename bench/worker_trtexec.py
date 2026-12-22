"""GPU-only latency with trtexec (runs in the container, launched by bench/run.py).

trtexec --useCudaGraph --noDataTransfers: per-query GPU compute time of the engine alone, queries issued back to
back (throughput regime). Per-query times come from --exportTimes; percentiles are computed here, not copied from
trtexec's text report (which is kept in the log). --no-cuda-graph drops --useCudaGraph: one launch per kernel, as in
bench/worker_e2e.py; the "definition" field of the JSON says which of the two ran.

Steady-state window for the power join: trtexec prints "Timing trace has N queries over T s" right after its
measurement loop ends. Every stdout line is stamped on arrival (time.time()); the window is
[t_end - T, t_end] with t_end = arrival time of the first line that follows the loop.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.stats import summarize_ms  # noqa: E402
from bench.sysinfo import container_metadata  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", required=True)
    ap.add_argument("--warmup-s", type=float, default=10)
    ap.add_argument("--duration-s", type=float, default=60)
    ap.add_argument("--min-iters", type=int, default=1000)
    ap.add_argument("--no-cuda-graph", action="store_true", help="run trtexec without --useCudaGraph")
    ap.add_argument("--out", required=True, help="output prefix (writes <out>.json, <out>.trtexec.log.gz, ...)")
    args = ap.parse_args()

    out = Path(args.out)
    times_json = out.with_name(out.name + ".times.json")
    use_graph = not args.no_cuda_graph
    cmd = ["trtexec", f"--loadEngine={args.engine}", *(["--useCudaGraph"] if use_graph else []), "--noDataTransfers",
           f"--warmUp={int(args.warmup_s * 1000)}", f"--duration={int(args.duration_s)}",
           f"--iterations={args.min_iters}", "--avgRuns=1", f"--exportTimes={times_json}"]
    t_launch = time.time()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    stamped: list[tuple[float, str]] = []
    assert p.stdout
    for line in p.stdout:
        stamped.append((time.time(), line))
    rc = p.wait()
    with gzip.open(out.with_name(out.name + ".trtexec.log.gz"), "wt") as f:
        f.writelines(f"{t:.6f}\t{l}" for t, l in stamped)
    if rc != 0:
        raise SystemExit(f"trtexec failed rc={rc}")

    t_start_inf = next(t for t, l in stamped if "Starting inference" in l)
    i_trace, (_, trace_line) = next((i, x) for i, x in enumerate(stamped) if "Timing trace has" in x[1])
    m = re.search(r"Timing trace has (\d+) queries over ([\d.]+) s", trace_line)
    n_q, trace_s = int(m.group(1)), float(m.group(2))
    # first line emitted after the loop: the trace line itself or an earlier post-loop line ("Warmup completed")
    i_end = next((i for i, (_, l) in enumerate(stamped) if "Warmup completed" in l), i_trace)
    t_end = stamped[min(i_end, i_trace)][0]
    t_start = t_end - trace_s

    times = json.loads(times_json.read_text())
    compute = [q["computeMs"] for q in times]
    latency = [q["latencyMs"] for q in times]
    enq = [q["endEnqMs"] - q["startEnqMs"] for q in times]
    span_s = (times[-1]["endComputeMs"] - times[0]["startComputeMs"]) / 1000
    with gzip.open(out.with_name(out.name + ".times.json.gz"), "wt") as f:
        json.dump(times, f)
    times_json.unlink()

    res = {
        "kind": "trtexec_gpu_only",
        "definition": "GPU compute time of the engine only: "
                      + ("CUDA graph launch" if use_graph else "NO CUDA graph (one launch per kernel)")
                      + ", no H2D/D2H (--noDataTransfers), "
                      "queries back to back (throughput regime, 1 execution context, batch 1).",
        "cuda_graph": use_graph,
        "engine": args.engine,
        "cmd": " ".join(cmd),
        "container": container_metadata(),
        "t_launch_unix": t_launch,
        "t_inference_started_unix": t_start_inf,
        "window_start_unix": t_start,
        "window_end_unix": t_end,
        "window_s": trace_s,
        "n_images": n_q,
        "throughput_img_s": n_q / trace_s,
        "trace_span_from_times_s": span_s,
        "gpu_compute_ms": summarize_ms(compute),
        "trtexec_latency_ms": summarize_ms(latency),
        "enqueue_ms": summarize_ms(enq),
        "trtexec_summary_lines": [l.strip() for _, l in stamped[i_trace:] if "[I]" in l][:40],
    }
    out.with_name(out.name + ".json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ("n_images", "window_s", "throughput_img_s", "gpu_compute_ms")}, indent=1))


if __name__ == "__main__":
    main()
