"""Why is a sleeping thread woken up late on this board, and does a real-time priority fix it? (host, stdlib, no root)

On every core, at the same time: one probe with the normal priority and one in SCHED_FIFO. Each sleeps 0.5 ms and records the
wake-ups more than 0.4 ms late. The normal one also names the threads of its core that used CPU meanwhile (/proc schedstat).
Kernel uevents are recorded over the same period (udevadm monitor). Needs `ulimit -r` >= the priority.
  python3 -m bench.core_stalls --out results/v2/generator/core_stalls.json      (45 s; nothing else must be measured meanwhile)
"""

from __future__ import annotations

import argparse
import collections
import ctypes
import glob
import json
import multiprocessing as mp
import os
import re
import subprocess
import time
from pathlib import Path

from bench.loadgen import FIFO_PRIORITY, PR_SET_TIMERSLACK

TICKS_S = 256 / 250  # 256 ticks of a 250 Hz kernel: what a 1 s kernel timer becomes in the timer wheel
UEVENT_PHASE_S = (0.045, 0.060)  # phase of the tj-thermal uevents in that period (uevents() below prints it)
PERIOD_S, LATE_MS = 0.0005, 0.4


def cpu_ns(paths: list[str]) -> dict[str, int]:
    out = {}
    for p in paths:
        try:
            with open(p + "/schedstat") as f:
                out[p] = int(f.read().split()[0])
        except OSError:
            pass
    return out


def threads_of(core: int) -> dict[str, str]:
    out = {}
    for p in glob.glob("/proc/[0-9]*/task/[0-9]*"):
        try:
            s = Path(p, "stat").read_text()
            ours = os.getpgid(int(p.split("/")[2])) == os.getpgrp()  # the other probes
        except OSError:
            continue
        end = s.rindex(")")
        if int(s[end + 2:].split()[36]) == core and not ours:
            out[p] = s[s.index("(") + 1:end]
    return out


def probe(core: int, fifo: bool, duration: float, q: mp.Queue) -> None:
    os.sched_setaffinity(0, {core})
    ctypes.CDLL(None).prctl(PR_SET_TIMERSLACK, 1, 0, 0, 0)
    names: dict[str, str] = {}
    if fifo:
        os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(FIFO_PRIORITY))
    else:
        names = threads_of(core)
    late, last, t_last, n = [], cpu_ns(list(names)), time.monotonic(), 0
    end = time.monotonic() + duration
    while (t := time.monotonic()) < end:
        time.sleep(PERIOD_S)
        now, n = time.monotonic(), n + 1
        ms = (now - t - PERIOD_S) * 1e3
        if ms > LATE_MS:
            e = {"late_ms": round(ms, 2), "phase_in_1.024_s": round(time.time() % TICKS_S, 3)}
            if names:
                cur = cpu_ns(list(names))
                used = sorted(((cur.get(p, 0) - last.get(p, 0)) / 1e6, c) for p, c in names.items())[::-1][:3]
                e["cpu_ms_by_thread_since_last_look"] = {c: round(v, 2) for v, c in used if v > 0.1}
                last, t_last = cur, now
            late.append(e)
        elif names and now - t_last > 0.1:
            last, t_last = cpu_ns(list(names)), now
    q.put({"core": core, "priority": f"SCHED_FIFO {FIFO_PRIORITY}" if fifo else "normal", "n_wakeups": n, "n_late": len(late),
           "n_late_1_ms": sum(e["late_ms"] > 1 for e in late), "max_late_ms": max((e["late_ms"] for e in late), default=0.0),
           "late": late})


def uevents(duration: float) -> dict:
    """Kernel uevents per device, and the phase of each burst in a 1.024 s period."""
    p = subprocess.run(["timeout", str(duration), "udevadm", "monitor", "--kernel"], capture_output=True, text=True)
    boot = time.time() - time.monotonic()
    n, phase = collections.Counter(), collections.defaultdict(set)
    for m in re.finditer(r"KERNEL\[([\d.]+)\] \w+ +(\S+)", p.stdout):
        n[m[2]] += 1
        phase[m[2]].add(round((boot + float(m[1])) % TICKS_S, 2))
    return {d: {"n": c, "phases_in_1.024_s": sorted(phase[d])[:8]} for d, c in n.most_common(5)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--duration-s", type=float, default=45)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    q: mp.Queue = mp.Queue()
    ps = [mp.Process(target=probe, args=(c, f, a.duration_s, q)) for c in sorted(os.sched_getaffinity(0)) for f in (False, True)]
    for p in ps:
        p.start()
    ue = uevents(a.duration_s)
    res = sorted((q.get() for _ in ps), key=lambda r: (r["priority"] != "normal", r["core"]))
    for p in ps:
        p.join()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tot = {k: sum(r["n_late"] for r in res if (r["priority"] == "normal") == (k == "normal")) for k in ("normal", "real_time")}
    a.out.write_text(json.dumps({"what": __doc__.split("\n")[0], "duration_s": a.duration_s, "sleep_ms": PERIOD_S * 1e3,
                                 "late_above_ms": LATE_MS, "n_late_total": tot, "kernel_uevents": ue, "probes": res}, indent=1))
    for r in res:
        print(f"core {r['core']} {r['priority']}: {r['n_late']} late, {r['n_late_1_ms']} above 1 ms, max {r['max_late_ms']} ms")
    print(f"total {tot}; uevents {ue}")


if __name__ == "__main__":
    main()
