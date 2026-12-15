#!/usr/bin/env bash
# Build the derived image used for every step of the study.
set -euo pipefail
# Usage: docker/build.sh [TAG]. Default = the measurement tag. Any other tag must be jmc:smoke-* (smoke tests on
# a clone must never move the measurement tag: a rebuild that misses the cache gives a different image id).
cd "$(dirname "$0")"
MEAS=jmc:r39.2-trt10.16-torch2.14.1
TAG="${1:-$MEAS}"
case "$TAG" in
  "$MEAS"|jmc:smoke-*) ;;
  *) echo "docker/build.sh: tag must be $MEAS or jmc:smoke-*" >&2; exit 1 ;;
esac
if [ "$TAG" = "$MEAS" ] && [ -n "${SMOKE:-}" ]; then
  echo "docker/build.sh: SMOKE set, refusing to build the measurement tag" >&2; exit 1
fi
docker build -t "$TAG" .
