#!/usr/bin/env bash
# Run a command in the study container, repo mounted at /workspace, as the calling (non-root) user.
# Every container launch in this repo must go through this script: files written into the bind-mounted repo
# then belong to the user. Root-owned files break git operations (reset/rebase cannot remove them).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
if [ "$(id -u)" -eq 0 ]; then
  echo "docker/run.sh: refusing to run as root (files in the repo would be root-owned)" >&2
  exit 1
fi
IMAGE="${JMC_IMAGE:-jmc:r39.2-trt10.16-torch2.14.1}"  # JMC_IMAGE: smoke tests only (bench/run.py refuses it)
rc=0
# rtprio: the load generator (bench/loadgen.py) runs in SCHED_FIFO; nothing else asks for it.
docker run --rm --runtime nvidia --ipc=host --ulimit rtprio=40 --user "$(id -u):$(id -g)" \
  -v "$REPO":/workspace -w /workspace \
  -e HOME=/workspace/data/home \
  "$IMAGE" "$@" || rc=$?
# Post-run guard: nothing in the repo may belong to another user.
foreign="$(find "$REPO" ! -user "$(id -u)" -print -quit 2>/dev/null || true)"
if [ -n "$foreign" ]; then
  echo "docker/run.sh: ERROR: file(s) in the repo not owned by $(id -un), e.g. $foreign" >&2
  echo "  list: find '$REPO' ! -user $(id -u)   fix: sudo chown -R $(id -u):$(id -g) '$REPO'" >&2
  [ "$rc" -eq 0 ] && rc=3
fi
exit "$rc"
