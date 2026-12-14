#!/usr/bin/env bash
# Build the derived image used for every step of the study.
set -euo pipefail
cd "$(dirname "$0")"
docker build -t jmc:r39.2-trt10.16-torch2.14.1 .
