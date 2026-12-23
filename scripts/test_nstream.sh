#!/usr/bin/env bash
# Functional tests of the v2 generator, worker, analysis and night script, without GPU (tests/). The groups mostly sleep:
# they run in parallel. Not while a measurement is running.
set -uo pipefail
cd "$(dirname "$0")/.."
pids=()
for g in test_nstream.Calendar test_nstream.Criteria test_nstream.LightLoad test_nstream.Overload test_nstream.Faults test_v2_curves_sh test_v2_curves test_v2_configs_sh test_v2_configs test_v2_decode_sh test_v2_decode test_v2_docs; do
  python3 -m unittest "tests.$g" 2>&1 | sed "s/^/[$g] /" &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
[ $rc -eq 0 ] && echo "ALL PASS" || echo "FAILED"
exit $rc
