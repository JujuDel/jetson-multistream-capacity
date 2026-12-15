"""Run metadata, stdlib only (runs on the host and in the container).

Host side (bench/run.py): L4T/JetPack, kernel, nvpmodel mode, jetson_clocks state, GPU/EMC/CPU frequencies and
governors, temperatures, docker image, git state. Container side (workers): TensorRT / CUDA / torch versions.

jetson_clocks --show needs root. Without root we INFER the state from sysfs: jetson_clocks pins min_freq = max_freq
on the GPU devfreq and on every CPU policy. The inference rule is written into the record.
"""

from __future__ import annotations

import glob
import json
import os
import platform
import re
import subprocess
import time
from pathlib import Path

GPU_DEVFREQ = "/sys/class/devfreq/17000000.gpu"
EMC_DEVFREQ = "/sys/class/devfreq/bwmgr"  # EMC bandwidth manager on Orin (cur_freq = EMC clock in Hz)


def _read(path: str) -> str | None:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def _int(path: str) -> int | None:
    v = _read(path)
    try:
        return int(v) if v is not None else None
    except ValueError:
        return None


def _run(cmd: list[str], timeout: float = 10) -> tuple[int, str]:
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as e:
        return -1, repr(e)


def devfreq(path: str) -> dict:
    return {k: (_read(f"{path}/{k}") if k == "governor" else _int(f"{path}/{k}"))
            for k in ("cur_freq", "min_freq", "max_freq", "governor")}


def cpu_policies() -> list[dict]:
    out = []
    for pol in sorted(glob.glob("/sys/devices/system/cpu/cpufreq/policy*")):
        out.append({
            "policy": Path(pol).name,
            "cpus": _read(f"{pol}/affected_cpus"),
            "governor": _read(f"{pol}/scaling_governor"),
            "cur_khz": _int(f"{pol}/scaling_cur_freq"),
            "min_khz": _int(f"{pol}/scaling_min_freq"),
            "max_khz": _int(f"{pol}/scaling_max_freq"),
            "hw_max_khz": _int(f"{pol}/cpuinfo_max_freq"),
        })
    return out


def online_cpus() -> str | None:
    return _read("/sys/devices/system/cpu/online")


def temperatures_c() -> dict[str, float]:
    out = {}
    for z in sorted(glob.glob("/sys/class/thermal/thermal_zone*")):
        t, v = _read(f"{z}/type"), _int(f"{z}/temp")
        if t and v is not None:
            out[t] = v / 1000.0
    return out


def nvpmodel() -> dict:
    rc, txt = _run(["nvpmodel", "-q"])
    m = re.search(r"NV Power Mode:\s*(\S+)", txt)
    ids = re.findall(r"^\s*(\d+)\s*$", txt, re.M)
    return {"mode": m.group(1) if m else None, "id": int(ids[0]) if ids else None, "raw": txt, "rc": rc}


def jetson_clocks_state(gpu: dict, cpus: list[dict]) -> dict:
    rc, txt = _run(["jetson_clocks", "--show"])
    if rc == 0:
        return {"source": "jetson_clocks --show", "raw": txt}
    gpu_pinned = gpu.get("min_freq") is not None and gpu.get("min_freq") == gpu.get("max_freq")
    cpu_pinned = bool(cpus) and all(c["min_khz"] == c["max_khz"] for c in cpus)
    return {
        "source": "inferred from sysfs (jetson_clocks --show needs root)",
        "rule": "active <=> GPU devfreq min_freq == max_freq AND every CPU policy scaling_min == scaling_max",
        "gpu_min_eq_max": gpu_pinned,
        "cpu_min_eq_max": cpu_pinned,
        "inferred_active": gpu_pinned and cpu_pinned,
    }


def l4t_release() -> dict:
    raw = _read("/etc/nv_tegra_release") or ""
    m = re.search(r"# R(\d+) \(release\), REVISION: ([\d.]+)", raw)
    return {"l4t": f"R{m.group(1)}.{m.group(2)}" if m else None, "raw_first_line": raw.splitlines()[0] if raw else None}


def jetpack_version() -> str | None:
    rc, txt = _run(["dpkg-query", "-W", "-f=${Version}", "nvidia-jetpack"])
    return txt if rc == 0 and txt else None


def git_state(repo: Path) -> dict:
    _, head = _run(["git", "-C", str(repo), "rev-parse", "HEAD"])
    try:  # not via _run: its .strip() would eat the leading status column of the first porcelain line
        dirty = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        dirty = ""
    return {"head": head, "dirty_tracked_files": [l[3:] for l in dirty.splitlines() if len(l) > 3]}


def docker_ps() -> dict:
    """Running containers (image, name, status, age only: no command line, no mounts, no ports)."""
    rc, txt = _run(["docker", "ps", "--no-trunc", "--format", "{{json .}}"])
    if rc != 0:
        return {"ok": False, "error": txt[:300], "containers": []}
    rows = []
    for line in txt.splitlines():
        try:
            c = json.loads(line)
        except ValueError:
            continue
        rows.append({"id": c.get("ID", "")[:12], "image": c.get("Image"), "names": c.get("Names"),
                     "status": c.get("Status"), "running_for": c.get("RunningFor")})
    return {"ok": True, "n_running": len(rows), "containers": rows}


def docker_image(image: str) -> dict:
    """Identity of the image a tag points to NOW: id (= manifest digest with the containerd image store),
    repo digests, creation time. A rebuild that moves the tag changes the id."""
    rc, txt = _run(["docker", "image", "inspect", "-f", "{{json .Id}}|{{json .RepoDigests}}|{{json .Created}}", image])
    if rc != 0:
        return {"name": image, "id": None, "repo_digests": None, "created": None}
    i, d, c = (json.loads(x) for x in txt.split("|", 2))
    return {"name": image, "id": i, "repo_digests": d, "created": c}


def clocks_snapshot() -> dict:
    gpu = devfreq(GPU_DEVFREQ)
    cpus = cpu_policies()
    return {"gpu_devfreq": gpu, "emc_devfreq": devfreq(EMC_DEVFREQ), "cpu_policies": cpus,
            "cpus_online": online_cpus(), "jetson_clocks": jetson_clocks_state(gpu, cpus)}


def host_metadata(repo: Path, image: str) -> dict:
    return {
        "time_unix": time.time(),
        "time_iso": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "machine": platform.machine(),
        "model": (_read("/proc/device-tree/model") or "").rstrip("\x00"),
        "l4t": l4t_release(),
        "jetpack_pkg": jetpack_version(),
        "jetpack_note": "L4T R39.2.2 = JetPack 7.2.2 (NVIDIA release mapping); jetpack_pkg is null if the "
                        "nvidia-jetpack meta-package is not installed",
        "kernel": platform.release(),
        "kernel_version": platform.version(),
        "nvpmodel": nvpmodel(),
        **clocks_snapshot(),
        "temperatures_c": temperatures_c(),
        "docker_image": docker_image(image),
        "git": git_state(repo),
    }


def container_metadata() -> dict:
    """Versions as seen by the worker process (call inside the container)."""
    import json as _json

    info: dict = {"python": platform.python_version()}
    try:
        import tensorrt as trt
        info["tensorrt"] = trt.__version__
    except ImportError:
        info["tensorrt"] = None
    try:
        import torch
        info["torch"] = torch.__version__
        info["torch_cuda"] = torch.version.cuda
        info["device"] = torch.cuda.get_device_name()
    except ImportError:
        pass
    v = _read("/usr/local/cuda/version.json")
    if v:
        info["cuda_toolkit"] = _json.loads(v).get("cuda", {}).get("version")
    rc, txt = _run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
    info["nvidia_driver"] = txt if rc == 0 else None
    rc, txt = _run(["trtexec", "--help"], timeout=20)
    m = re.search(r"TensorRT v(\d+)", txt)
    info["trtexec_version"] = m.group(1) if m else None
    info["env_CUDA_MODULE_LOADING"] = os.environ.get("CUDA_MODULE_LOADING")
    return info


# --- host activity (background load that could disturb a measurement) -------------------------------------------
VSCODE_MARKERS = (".vscode-server", "vscode-server")
AGENT_COMMS = ("node", "claude")


def _proc_snapshot() -> dict[int, dict]:
    page = os.sysconf("SC_PAGE_SIZE")
    out = {}
    for d in glob.glob("/proc/[0-9]*"):
        try:
            pid = int(d.rsplit("/", 1)[1])
            stat = Path(f"{d}/stat").read_text()
            comm = stat[stat.index("(") + 1: stat.rindex(")")]
            f = stat[stat.rindex(")") + 2:].split()
            ticks = int(f[11]) + int(f[12])  # utime + stime
            rss = int(Path(f"{d}/statm").read_text().split()[1]) * page
            cmd = Path(f"{d}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except (OSError, ValueError, IndexError):
            continue
        out[pid] = {"comm": comm, "ticks": ticks, "rss": rss, "cmd": cmd}
    return out


def _cpu_total_ticks() -> tuple[int, int]:
    f = [int(x) for x in Path("/proc/stat").read_text().splitlines()[0].split()[1:]]
    idle = f[3] + f[4]  # idle + iowait
    return sum(f), idle


def host_activity(sample_s: float = 1.0, top_n: int = 10) -> dict:
    """Load average, top processes by CPU (measured over sample_s) and by RSS, VS Code server / agent presence.

    Privacy: only process names (comm) are stored, never command lines (they may hold paths or secrets); command
    lines are read only to detect markers. CPU % is per core (100 = one core busy) over the sample window.
    """
    hz = os.sysconf("SC_CLK_TCK")
    t0, i0 = _cpu_total_ticks()
    a = _proc_snapshot()
    time.sleep(sample_s)
    t1, i1 = _cpu_total_ticks()
    b = _proc_snapshot()
    procs = []
    for pid, p in b.items():
        cpu = 100.0 * (p["ticks"] - a[pid]["ticks"]) / hz / sample_s if pid in a else None
        procs.append({"pid": pid, "comm": p["comm"], "cpu_pct": None if cpu is None else round(cpu, 1),
                      "rss_mb": round(p["rss"] / 2**20, 1), "_cmd": p["cmd"]})

    def group(pred) -> dict:
        g = [p for p in procs if pred(p)]
        return {"present": bool(g), "n_procs": len(g), "comms": sorted({p["comm"] for p in g}),
                "cpu_pct": round(sum(p["cpu_pct"] or 0 for p in g), 1), "rss_mb": round(sum(p["rss_mb"] for p in g), 1)}

    vscode = group(lambda p: any(m in p["_cmd"] for m in VSCODE_MARKERS))
    agent = group(lambda p: p["comm"] in AGENT_COMMS or "claude" in p["_cmd"].split(" ")[0].lower())
    clean = [{k: v for k, v in p.items() if k != "_cmd"} for p in procs]
    la = Path("/proc/loadavg").read_text().split()
    return {
        "loadavg": {"1m": float(la[0]), "5m": float(la[1]), "15m": float(la[2]), "running_total": la[3]},
        "cpu_busy_pct_all_cores": round(100.0 * (1 - (i1 - i0) / max(t1 - t0, 1)), 1),
        "sample_s": sample_s,
        "n_processes": len(procs),
        "top_cpu": sorted(clean, key=lambda p: -(p["cpu_pct"] or 0))[:top_n],
        "top_rss": sorted(clean, key=lambda p: -p["rss_mb"])[:top_n],
        "vscode_server": vscode,
        "agent_node_or_claude": agent,
        "privacy": "process names only; command lines read for marker detection, not stored",
    }


if __name__ == "__main__":
    import json
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "--container":
        print(json.dumps(container_metadata(), indent=2))
    elif len(sys.argv) > 1 and sys.argv[1] == "--activity":
        print(json.dumps(host_activity(), indent=2))
    else:
        print(json.dumps(host_metadata(Path(__file__).resolve().parents[1], "jmc:r39.2-trt10.16-torch2.14.1"),
                         indent=2))
