"""Check that the current measurement image matches docker/requirements.lock.txt (host side, stdlib only).

Runs `pip freeze` in the image through docker/run.sh and compares every pinned `name==version` of the lock file.
Writes results/env/image_lock_check.json with the image identity (id, repo digests, creation time), the base image
recorded in docker/BASE_IMAGE, and the list of mismatches (empty = all pins satisfied).
Usage: python3 bench/check_image_lock.py
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from bench import sysinfo  # noqa: E402
from bench.run import IMAGE  # noqa: E402


def norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name.lower())


def pins(text: str) -> dict[str, str]:
    out = {}
    for line in text.splitlines():
        line = line.split("#")[0].strip().rstrip("\\").strip()
        if "==" in line and not line.startswith("-"):
            name, ver = line.split("==", 1)
            out[norm(name.split("[")[0])] = ver.split(";")[0].split()[0]
    return out


def main() -> None:
    lock = pins((REPO / "docker/requirements.lock.txt").read_text())
    p = subprocess.run(["./docker/run.sh", "pip", "freeze"], cwd=REPO, capture_output=True, text=True)
    if p.returncode != 0:
        raise SystemExit(f"pip freeze failed rc={p.returncode}: {p.stderr[-500:]}")
    frozen = pins(p.stdout)
    mism = [{"package": n, "lock": v, "image": frozen.get(n)} for n, v in sorted(lock.items()) if frozen.get(n) != v]
    res = {
        "time_iso": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "image": sysinfo.docker_image(IMAGE),
        "base_image_file": (REPO / "docker/BASE_IMAGE").read_text().strip(),
        "n_pinned_in_lock": len(lock),
        "n_installed": len(frozen),
        "mismatches": mism,
        "all_pins_match": not mism,
    }
    out = REPO / "results/env/image_lock_check.json"
    out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({k: res[k] for k in ("n_pinned_in_lock", "all_pins_match", "mismatches")}))


if __name__ == "__main__":
    main()
