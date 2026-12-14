#!/usr/bin/env bash
# Run a command in the study container, repo mounted at /workspace.
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
exec docker run --rm --runtime nvidia --ipc=host --user "$(id -u):$(id -g)" \
  -v "$REPO":/workspace -w /workspace \
  -e HOME=/workspace/data/home \
  jmc:r39.2-trt10.16-torch2.14.1 "$@"
