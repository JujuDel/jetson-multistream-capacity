#!/usr/bin/env bash
# Functional tests of the v2 generator, worker and analysis, without GPU (tests/test_nstream.py). The groups mostly sleep:
# they run in parallel. Not while a measurement is running.
set -uo pipefail
cd "$(dirname "$0")/.."
pids=()
for g in Calendar Criteria LightLoad Overload Faults; do
  python3 -m unittest "tests.test_nstream.$g" 2>&1 | sed "s/^/[$g] /" &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
[ $rc -eq 0 ] && echo "ALL PASS" || echo "FAILED"
exit $rc
