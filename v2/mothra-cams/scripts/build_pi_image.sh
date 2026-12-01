#!/usr/bin/env bash
# Build the Pi image server on the build Pi and push it to elytron's registry.
# Run from the repo root on an arm64 Bookworm Pi:
#   scripts/build_pi_image.sh
# Pis then pick it up with `mcli cams pull` + `mcli cams cycle`.
set -euo pipefail

REGISTRY="${REGISTRY:-10.14.11.220:5000}"
IMAGE="${REGISTRY}/mothra-cams"
SHA="$(git rev-parse --short HEAD 2>/dev/null || echo nogit)"

if ! ls vendor/zwo/armv8/libASICamera2.so* >/dev/null 2>&1; then
    echo "Missing vendor/zwo/armv8/libASICamera2.so* (copy from ASI SDK lib/armv8/)" >&2
    exit 1
fi

docker build -f docker/pi.Dockerfile -t "${IMAGE}:latest" -t "${IMAGE}:${SHA}" .
docker push "${IMAGE}:latest"
docker push "${IMAGE}:${SHA}"   # kept for rollback; Pis always run :latest
echo "Pushed ${IMAGE}:latest (${SHA})"
