"""Remove the absolute repository path from result files before publication (stdlib only).

Records written before 2026-12-15 store the worker command with the absolute path of docker/run.sh
(e.g. "/home/<user>/.../docker/run.sh"), which leaks the user name and home layout. This rewrites, in every
results/**/*.json, each STRING value containing "<repo>/" to the repo-relative form ("./"). Numbers, keys and
structure are untouched; files without a match are not rewritten. --check only reports.
Usage: python3 scripts/redact_abs_paths.py [--check]
"""

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def redact(o, prefix: str, counter: list[int]):
    if isinstance(o, dict):
        return {k: redact(v, prefix, counter) for k, v in o.items()}
    if isinstance(o, list):
        return [redact(v, prefix, counter) for v in o]
    if isinstance(o, str) and prefix in o:
        counter[0] += o.count(prefix)
        return o.replace(prefix, "./")
    return o


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="report only, do not rewrite")
    args = ap.parse_args()
    prefix = f"{REPO}/"
    total_files = total_hits = 0
    for f in sorted((REPO / "results").rglob("*.json")):
        text = f.read_text()
        if prefix not in text:
            continue
        counter = [0]
        data = redact(json.loads(text), prefix, counter)
        total_files += 1
        total_hits += counter[0]
        if not args.check:
            f.write_text(json.dumps(data, indent=2))
    print(f"{'would redact' if args.check else 'redacted'} {total_hits} occurrence(s) in {total_files} file(s)")
    leftover = [str(f.relative_to(REPO)) for f in (REPO / "results").rglob("*") if f.is_file()
                and f.suffix != ".gz" and prefix in f.read_text(errors="ignore")]
    if leftover and not args.check:
        print("still containing the prefix (non-JSON):", leftover)


if __name__ == "__main__":
    main()
