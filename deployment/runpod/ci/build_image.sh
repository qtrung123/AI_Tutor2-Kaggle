#!/usr/bin/env bash
# Build the RunPod image exactly as CI and the publish workflow do (one definition, no drift).
#   deployment/runpod/ci/build_image.sh <local-tag> [log-dir]
# The image records the commit it was built from (label org.opencontainers.image.revision and
# /opt/ai-tutor/versions.txt). Nothing is pushed here.
set -Eeuo pipefail
IMAGE="${1:?usage: build_image.sh <local-tag> [log-dir]}"
LOG_DIR="${2:-.}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
GIT_SHA="$(git -C "$ROOT" rev-parse HEAD)"
mkdir -p "$LOG_DIR"

docker build --progress=plain -f "$ROOT/deployment/runpod/Dockerfile" --build-arg "GIT_SHA=$GIT_SHA" -t "$IMAGE" "$ROOT" \
  2>&1 | tee "$LOG_DIR/docker-build.log"

revision="$(docker image inspect -f '{{index .Config.Labels "org.opencontainers.image.revision"}}' "$IMAGE")"
[[ "$revision" == "$GIT_SHA" ]] || { echo "image revision label '$revision' != $GIT_SHA" >&2; exit 1; }
docker image ls "$IMAGE" --format 'Image size: {{.Size}}'
docker run --rm --entrypoint cat "$IMAGE" /opt/ai-tutor/versions.txt | tee "$LOG_DIR/versions.txt"
grep -qx "git_sha=$GIT_SHA" "$LOG_DIR/versions.txt" || { echo "versions.txt does not record $GIT_SHA" >&2; exit 1; }
docker run --rm --entrypoint cat "$IMAGE" /opt/ai-tutor/pip-freeze.txt >"$LOG_DIR/pip-freeze.txt"
echo "Built $IMAGE from $GIT_SHA"
