#!/usr/bin/env bash
# v2 step 1: validation of the N-stream worker at N = 1 and of the generator at N = 8 (docs/v2_protocol.md, section 7, A8).
# 25 W, jetson_clocks on, host side, in tmux:
#   tmux -L jmc new -d -s v2n1 'scripts/v2_step1_n1.sh'     log: results/v2/step1/run_n1.log
# It waits for `sudo jetson_clocks` (user). About 22 min: 11 repetitions of about 1 min 50.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/v2/step1
exec > >(tee -a results/v2/step1/run_n1.log) 2>&1
log() { echo "[v2n1 $(date '+%F %T')] $*"; }
clocks_active() { python3 -c "from bench import sysinfo; import sys; sys.exit(0 if sysinfo.clocks_snapshot()['jetson_clocks']['inferred_active'] else 1)"; }
ns() { python3 -m bench.run --kind nstream --expect-mode 25W --expect-clocks on --out-root results/v2/nstream \
         --engine data/engines/rfdetr-nano_b1_op17_fp16_trt10.16.engine --ref results/v2/step1/detections_ref.json "$@"; }

n=0
until clocks_active; do
  [ $((n % 60)) -eq 0 ] && log "WAITING for jetson_clocks (sudo jetson_clocks)"
  n=$((n + 1)); sleep 5
done
log "jetson_clocks on; $(sha256sum docs/v2_protocol.md)"
ns --reps 3 --tag n1_closed  --n 1 --mode serial --source closed     # must reproduce v1, else stop
python3 -m bench.v2_step1 --gate-closed || { log "closed loop does not reproduce v1: STOP"; exit 1; }
ns --reps 1 --tag n8_null    --n 8 --mode null                       # generator alone
ns --reps 1 --tag n8_serial  --n 8 --mode serial                     # generator under load; must break
ns --reps 3 --tag n1_gen     --n 1 --mode serial                     # N = 1 at 15 fps
ns --reps 3 --tag n1_virtual --n 1 --mode serial --source virtual    # same schedule, no generator, no pipe
python3 -m bench.v2_step1 || { log "a blocking check FAILED"; exit 1; }
log "DONE"
