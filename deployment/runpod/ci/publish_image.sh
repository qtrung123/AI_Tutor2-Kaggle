#!/usr/bin/env bash
# Push an already built AND smoke-tested local image to GHCR. Used only by .github/workflows/runpod-publish.yml
# after `docker login ghcr.io`; it never builds anything itself.
#   deployment/runpod/ci/publish_image.sh <local-image> <ghcr-repository> [version]
#     ghcr-repository: ghcr.io/<owner>/ai-tutor-runpod (lowercase)      version: optional vMAJOR.MINOR.PATCH
#
# Tags: sha-<full commit> always (traceable), plus the version if given. Never `latest` (RunPod should pin
# the digest). Existing tags are never overwritten. The package must stay private: before the push it refuses
# to add to an anonymously pullable (public) package, and after the push it verifies an anonymous pull is
# refused, failing loudly otherwise.
# Output: the pushed reference with its digest (also in $PUBLISH_OUT_DIR/image-ref.txt when set).
set -Eeuo pipefail
LOCAL="${1:?usage: publish_image.sh <local-image> <ghcr-repository> [version]}"
REPO="${2:?ghcr repository required}"
VERSION="${3:-}"

[[ "$REPO" =~ ^ghcr\.io/[a-z0-9._-]+/[a-z0-9._/-]+$ ]] || { echo "invalid repository '$REPO' (lowercase ghcr.io/<owner>/<name>)" >&2; exit 2; }
[[ -z "$VERSION" || "$VERSION" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]] || { echo "version must look like v1.2.3" >&2; exit 2; }
revision="$(docker image inspect -f '{{index .Config.Labels "org.opencontainers.image.revision"}}' "$LOCAL")"
[[ "$revision" =~ ^[0-9a-f]{40}$ ]] || { echo "the image has no commit label (build it with build_image.sh)" >&2; exit 1; }

path="${REPO#ghcr.io/}"
# anonymously_pullable TAG: 0 when anyone can pull it without credentials (i.e. the package is public).
anonymously_pullable() {
  local token code
  token="$(curl -fsS --max-time 20 "https://ghcr.io/token?scope=repository:${path}:pull" 2>/dev/null |
           sed -n 's/.*"token"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' || true)"
  [[ -n "$token" ]] || return 1
  code="$(curl -sS --max-time 20 -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $token" \
          -H 'Accept: application/vnd.oci.image.index.v1+json, application/vnd.oci.image.manifest.v1+json, application/vnd.docker.distribution.manifest.v2+json, application/vnd.docker.distribution.manifest.list.v2+json' \
          "https://ghcr.io/v2/${path}/manifests/$1" || true)"
  [[ "$code" == "200" ]]
}

tags=("sha-$revision")
[[ -n "$VERSION" ]] && tags+=("$VERSION")

for tag in "${tags[@]}"; do
  if anonymously_pullable "$tag"; then
    echo "REFUSING: $REPO:$tag is publicly pullable. Make the package private (Package settings) first." >&2; exit 1
  fi
  if docker manifest inspect "$REPO:$tag" >/dev/null 2>&1; then
    echo "REFUSING: $REPO:$tag already exists; published tags are never overwritten (use a new version)." >&2; exit 1
  fi
done

for tag in "${tags[@]}"; do
  docker tag "$LOCAL" "$REPO:$tag"
  docker push "$REPO:$tag"
done

digest_ref="$(docker image inspect -f '{{range .RepoDigests}}{{println .}}{{end}}' "$REPO:sha-$revision" | grep -m1 "^$REPO@sha256:" || true)"
[[ -n "$digest_ref" ]] || { echo "could not read the pushed digest" >&2; exit 1; }

if anonymously_pullable "sha-$revision"; then
  echo "::error::$REPO is PUBLIC: anyone can pull it. Set it to private now: GitHub > Your profile > Packages > ai-tutor-runpod > Package settings > Change visibility." >&2
  exit 1
fi
echo "Verified: an anonymous pull of $REPO:sha-$revision is refused (private package)."

if [[ -n "${PUBLISH_OUT_DIR:-}" ]]; then
  mkdir -p "$PUBLISH_OUT_DIR"
  printf '%s\n' "$digest_ref" >"$PUBLISH_OUT_DIR/image-ref.txt"
fi
echo "Published: $digest_ref"
for tag in "${tags[@]}"; do echo "  tag: $REPO:$tag"; done
echo "  commit: $revision"
