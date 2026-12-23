"""Load generator: one process, one thread, all cameras (stdlib only). Started by bench/worker_nstream.py.

It sleeps until the absolute due time of the next frame, stamps it and writes a 32-byte descriptor to a pipe. The pixels
are already in the worker's memory. It never waits for the worker: the pipe is non-blocking, and a full pipe ends the run
(status "pipe_full", run invalid) instead of dropping a frame or shifting the schedule.
It runs in SCHED_FIFO: its core is reserved against the pipeline only, and with the normal priority any system thread that
lands there delays it by several ms (bench/core_stalls.py; protocol, A12). Without the right to do so, the run is invalid.
Protocol with the parent: prints "ready", reads T0 (CLOCK_MONOTONIC, ns) on stdin, prints one JSON status line at the end.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench.arrivals import DESC, NS, phases_ns, schedule  # noqa: E402

PR_SET_TIMERSLACK = 29
FIFO_PRIORITY = 40  # above every normal thread and the timer threads (1), below the interrupt threads (50)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fd", type=int, required=True)
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--phases", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--total-s", type=float, required=True)
    ap.add_argument("--n-images", type=int, required=True)
    ap.add_argument("--core", type=int, required=True)
    a = ap.parse_args()

    os.sched_setaffinity(0, {a.core})
    slack_rc = ctypes.CDLL(None).prctl(PR_SET_TIMERSLACK, 1, 0, 0, 0)  # default 50 us
    try:
        os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(FIFO_PRIORITY))
    except PermissionError:
        pass  # reported below
    os.set_blocking(a.fd, False)
    sched = schedule(phases_ns(a.n, a.phases, a.seed), a.total_s)
    gc.collect()
    gc.freeze()
    gc.disable()
    print("ready", flush=True)
    line = sys.stdin.readline()
    if not line:  # the worker died before T0
        return
    t0 = int(line)

    status, n = "ok", 0
    now, sleep, write, pack = time.monotonic_ns, time.sleep, os.write, DESC.pack
    try:
        for f in sched:
            due = t0 + f.due
            while (dt := due - now()) > 0:
                sleep(dt / NS)
            write(a.fd, pack(f.cam, (f.cam + f.k) % a.n_images, f.k, due, now(), n))
            n += 1
    except BlockingIOError:
        status = "pipe_full"
    except BrokenPipeError:
        status = "consumer_gone"
    os.close(a.fd)
    print(json.dumps({"status": status, "n_scheduled": len(sched), "n_emitted": n, "core": a.core,
                      "timer_slack_set": slack_rc == 0,
                      "real_time": os.sched_getscheduler(0) == os.SCHED_FIFO}), flush=True)


if __name__ == "__main__":
    main()
