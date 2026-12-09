#!/usr/bin/env bash
# Smoke test of the RunPod image on a CPU-only Linux host with Docker (GitHub Actions). No GPU, no real
# credentials, no model download, nothing published. A fake `ollama` (deployment/runpod/ci/fake_ollama.py)
# is mounted and put first on PATH; everything else is the real image: start.sh, start_kaggle.sh, FastAPI,
# Node, nginx, the volume layout, backups, stop/restore and the documented Kaggle migration.
#
#   deployment/runpod/ci/smoke_test.sh <image>
#
# Steps:
#   1  image metadata: tini entrypoint, start.sh, no EXPOSE; no credentials/databases/models/.git inside;
#      LF scripts; pinned tool versions
#   2  without a volume at /workspace the container refuses to start the app (and stays up for debugging)
#   3  first boot on an empty volume: app ready, readiness CSV, boot backup, state on the volume
#   4  nothing internal is reachable from another container; every listener is loopback-only
#   5  documented migration: stop.sh -> setup.sh --from-kaggle-dataset (fake Kaggle CLI) -> start.sh --services-only
#   6  docker stop (SIGTERM): graceful stop + final backup; a replacement container on the same volume keeps
#      every account
#   7  restore.sh --latest round trip
set -Eeuo pipefail

IMAGE="${1:?usage: smoke_test.sh <image>}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUN_ID="ai-tutor-smoke-$$"
WORK="${SMOKE_WORK_DIR:-$(mktemp -d)}"
VOLUME="$RUN_ID-volume"
NETWORK="$RUN_ID-net"
POD="$RUN_ID-pod"
APP=/opt/ai-tutor/app
RUNPOD="$APP/deployment/runpod"
READY_TIMEOUT="${SMOKE_READY_TIMEOUT:-420}"
IMAGE_PATH="/ci/bin:/opt/ai-tutor/venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
MIGRATED_EMAIL="migrated@example.com"
NEW_EMAIL="created-on-runpod@example.com"
PASSWORD="ci-only-password-123"   # throwaway account inside a throwaway container

step() { printf '\n==== %s\n' "$*"; }
pass() { printf '  PASS %s\n' "$*"; }
die() {
  printf '  FAIL %s\n' "$*"
  for container in $(docker ps -a --filter "name=$RUN_ID" --format '{{.Names}}'); do
    echo "---- docker logs $container (last 150 lines)"
    docker logs --tail 150 "$container" 2>&1 || true
    docker logs "$container" >"$WORK/logs/$container.log" 2>&1 || true
  done
  docker run --rm -v "$VOLUME:/workspace" --entrypoint bash "$IMAGE" -c \
    'tar -C /workspace/ai-tutor -cf - logs benchmarks 2>/dev/null' >"$WORK/logs/volume-logs.tar" 2>/dev/null || true
  exit 1
}
cleanup() {
  docker ps -a --filter "name=$RUN_ID" --format '{{.Names}}' | xargs -r docker rm -f >/dev/null 2>&1 || true
  docker volume rm -f "$VOLUME" >/dev/null 2>&1 || true
  docker network rm "$NETWORK" >/dev/null 2>&1 || true
}
trap cleanup EXIT
trap 'die "unexpected error at line $LINENO"' ERR

mkdir -p "$WORK/ci" "$WORK/logs" "$WORK/kaggle-snapshot"
# Copy the CI fixtures (git may not keep their executable bit, e.g. from a Windows commit).
cp -a "$HERE/." "$WORK/ci/"
chmod 755 "$WORK/ci/bin/"* "$WORK/ci/"*.py
sed -i 's/\r$//' "$WORK/ci/bin/"* 2>/dev/null || true

# in_pod <container> <shell command>: run with the RunPod environment (env.sh) inside the container.
in_pod() { local container="$1"; shift; docker exec "$container" bash -c "source $RUNPOD/env.sh && $*"; }
# logs_contain <container> <text>: no `docker logs | grep -q` pipe, which pipefail can turn into a false negative.
logs_contain() { docker logs "$1" >"$WORK/logs/current.log" 2>&1 || true; grep -qF -- "$2" "$WORK/logs/current.log"; }

wait_ready() {
  local container="$1" started
  started="$(date +%s)"
  until docker exec "$container" test -f /run/ai-tutor/ready.json 2>/dev/null; do
    [[ "$(docker inspect -f '{{.State.Running}}' "$container")" == "true" ]] || die "$container exited before it was ready"
    if logs_contain "$container" 'The container stays up so you can inspect it'; then
      die "$container reported a startup failure"
    fi
    (( $(date +%s) - started < READY_TIMEOUT )) || die "$container not ready within ${READY_TIMEOUT}s"
    sleep 3
  done
  pass "$container ready after $(( $(date +%s) - started ))s (CPU runner, fake Ollama: not a RunPod timing)"
}

start_pod() {  # start_pod <name>: a "Pod" = the image + the persistent volume + CI fixtures, no published port
  docker run -d --name "$1" --network "$NETWORK" \
    -v "$VOLUME:/workspace" -v "$WORK/ci:/ci:ro" -v "$WORK/kaggle-snapshot:/kaggle-snapshot:ro" \
    -e PATH="$IMAGE_PATH" -e AI_TUTOR_TUNNEL_MODE=none -e FAKE_KAGGLE_SNAPSHOT=/kaggle-snapshot \
    -e AI_TUTOR_STOP_TIMEOUT=10 \
    "$IMAGE" >/dev/null
}

# ---------------------------------------------------------------------------------------------------
step "1. Image metadata and contents"
[[ "$(docker image inspect -f '{{json .Config.Entrypoint}}' "$IMAGE")" == '["/usr/bin/tini","--"]' ]] || die "entrypoint is not tini"
docker image inspect -f '{{json .Config.Cmd}}' "$IMAGE" | grep -q 'deployment/runpod/start.sh' || die "CMD is not start.sh"
exposed="$(docker image inspect -f '{{json .Config.ExposedPorts}}' "$IMAGE")"
[[ "$exposed" == "null" || "$exposed" == "{}" ]] || die "image exposes ports: $exposed"
pass "entrypoint tini -> start.sh, no EXPOSE"
docker run --rm --entrypoint bash "$IMAGE" -c '
  set -e
  cat /opt/ai-tutor/versions.txt
  bad="$(find /opt/ai-tutor/app \( -name ".git" -o -name ".env" -o -name ".env.*" -o -name "*.db" -o -name "*.sqlite" \
        -o -name "*.sqlite3" -o -name "*.gguf" -o -name "*.safetensors" -o -name "kaggle.json" -o -name "*.pem" \
        -o -name "*.key" -o -name "node_modules" -o -path "*/ci/*" -o -name "*.ipynb" \) -print)"
  for dir in data vectorstore tests docs; do [ ! -e "/opt/ai-tutor/app/$dir" ] || bad="$bad /opt/ai-tutor/app/$dir"; done
  [ -z "$bad" ] || { echo "forbidden content in the image: $bad"; exit 1; }
  if grep -l $(printf "\r") /opt/ai-tutor/app/deployment/*.sh /opt/ai-tutor/app/deployment/runpod/*.sh \
       /opt/ai-tutor/app/deployment/runpod/nginx.conf.template; then echo "CRLF line endings above"; exit 1; fi
  [ ! -e /workspace/ai-tutor ] || { echo "state baked into the image"; exit 1; }
  ls /opt/ai-tutor/app/backend/main.py /opt/ai-tutor/app/frontend/index.html /opt/ai-tutor/app/prompts >/dev/null
  test -x /usr/bin/ollama && test -x /usr/local/bin/cloudflared && test -x /usr/local/bin/node
' || die "image content check"
pass "no credentials, databases, models, .git, tests or CI fixtures in the image; LF scripts"

# ---------------------------------------------------------------------------------------------------
step "2. No persistent volume -> the app is not started"
docker network create "$NETWORK" >/dev/null
docker run -d --name "$RUN_ID-novolume" -e AI_TUTOR_TUNNEL_MODE=none "$IMAGE" >/dev/null
for _ in $(seq 1 30); do logs_contain "$RUN_ID-novolume" 'is not a mounted volume' && break; sleep 1; done
logs_contain "$RUN_ID-novolume" 'is not a mounted volume' || die "no refusal without a volume"
[[ "$(docker inspect -f '{{.State.Running}}' "$RUN_ID-novolume")" == "true" ]] || die "container exited instead of holding"
! docker exec "$RUN_ID-novolume" bash -c 'curl -fsS --max-time 2 http://127.0.0.1:8000/api/health' >/dev/null 2>&1 || die "backend started without a volume"
docker rm -f "$RUN_ID-novolume" >/dev/null
pass "refused, container held for debugging, no backend"

# ---------------------------------------------------------------------------------------------------
step "3. First boot on an empty volume"
docker volume create "$VOLUME" >/dev/null
# The Kaggle-like snapshot used in step 5 (built with the image's own code, outside the volume).
docker run --rm -v "$WORK/kaggle-snapshot:/snap" -v "$WORK/ci:/ci:ro" --entrypoint python "$IMAGE" \
  /ci/app_check.py seed /snap/data "$MIGRATED_EMAIL" "$PASSWORD" || die "could not seed the Kaggle-like snapshot"
start_pod "$POD"
wait_ready "$POD"
in_pod "$POD" 'python /ci/app_check.py health && python /ci/app_check.py page' || die "app not healthy through nginx"
in_pod "$POD" 'test -f "$AI_TUTOR_DATABASE_PATH" && [[ "$AI_TUTOR_DATABASE_PATH" == /workspace/ai-tutor/state/data/* ]] &&
  test -f /workspace/ai-tutor/state/vectorstore/.embedding_model && test -d /workspace/ai-tutor/ollama/models' || die "state not on the volume"
in_pod "$POD" 'grep -q ",ready-no-tunnel," /workspace/ai-tutor/benchmarks/startup_readiness.csv' || die "no readiness row"
for _ in $(seq 1 30); do in_pod "$POD" 'ls /workspace/ai-tutor/backups/ai-tutor-state-*-boot.tar.gz' >/dev/null 2>&1 && break; sleep 2; done
in_pod "$POD" 'ls /workspace/ai-tutor/backups/ai-tutor-state-*-boot.tar.gz' >/dev/null || die "no boot backup"
pass "app healthy behind nginx; SQLite, Chroma, models dir, readiness CSV and boot backup on /workspace"

# ---------------------------------------------------------------------------------------------------
step "4. Internal services are not exposed"
[[ -z "$(docker port "$POD")" ]] || die "ports published: $(docker port "$POD")"
pod_ip="$(docker inspect -f "{{(index .NetworkSettings.Networks \"$NETWORK\").IPAddress}}" "$POD")"
docker run --rm --network "$NETWORK" --entrypoint bash "$IMAGE" -c "
  for port in 7860 8000 3000 11434; do
    if curl -sS --max-time 3 -o /dev/null http://$pod_ip:\$port/ 2>/dev/null; then echo \"reachable: $pod_ip:\$port\"; exit 1; fi
  done" || die "a service is reachable from another container"
in_pod "$POD" "bash $RUNPOD/healthcheck.sh --quick" || die "healthcheck (loopback listeners)"
pass "no published port; 7860/8000/3000/11434 refused from the network; all listeners loopback"

# ---------------------------------------------------------------------------------------------------
step "5. Documented Kaggle migration (RUNPOD_DEPLOYMENT.md section 4, step 4)"
in_pod "$POD" "bash $RUNPOD/stop.sh --no-backup" || die "stop.sh"
in_pod "$POD" "KAGGLE_USERNAME=ci KAGGLE_KEY=ci bash $RUNPOD/setup.sh --from-kaggle-dataset ci/ai-tutor-state" || die "setup.sh migration"
in_pod "$POD" "ls -d /workspace/ai-tutor/state/pre-restore-*" >/dev/null || die "first-boot state was not kept aside"
in_pod "$POD" "bash $RUNPOD/start.sh --services-only" || die "start.sh --services-only"
in_pod "$POD" "python /ci/app_check.py health && python /ci/app_check.py login $MIGRATED_EMAIL $PASSWORD" || die "migrated account cannot log in"
in_pod "$POD" 'ls /workspace/ai-tutor/state/data/users/*/kaggle-lecture.txt' >/dev/null || die "migrated upload missing"
refusal_status=0
refusal="$(in_pod "$POD" "KAGGLE_USERNAME=ci KAGGLE_KEY=ci bash $RUNPOD/setup.sh --from-kaggle-dataset ci/ai-tutor-state" 2>&1)" ||
  refusal_status=$?
(( refusal_status != 0 )) && grep -qF "the app is running" <<<"$refusal" || die "setup.sh must refuse to migrate while the app runs"
pass "stop -> setup --from-kaggle-dataset -> start --services-only; migrated login + upload ok; refused while running"

# ---------------------------------------------------------------------------------------------------
step "6. Graceful stop (SIGTERM) and replacement Pod on the same volume"
in_pod "$POD" "python /ci/app_check.py signup $NEW_EMAIL $PASSWORD" || die "signup"
docker stop -t 90 "$POD" >/dev/null
logs_contain "$POD" 'SIGTERM: stopping services gracefully' || die "no graceful SIGTERM handling"
logs_contain "$POD" 'safe to Stop the Pod' || die "stop.sh did not finish on SIGTERM"
[[ "$(docker inspect -f '{{.State.ExitCode}}' "$POD")" == "0" ]] || die "non-zero exit after SIGTERM"
docker rm "$POD" >/dev/null
start_pod "$POD-2"
wait_ready "$POD-2"
in_pod "$POD-2" 'ls /workspace/ai-tutor/backups/ai-tutor-state-*-sigterm.tar.gz' >/dev/null || die "no SIGTERM backup"
in_pod "$POD-2" "python /ci/app_check.py login $MIGRATED_EMAIL $PASSWORD && python /ci/app_check.py login $NEW_EMAIL $PASSWORD" ||
  die "accounts lost across the replacement"
[[ "$(in_pod "$POD-2" 'grep -c "^" /workspace/ai-tutor/benchmarks/startup_readiness.csv')" -ge 3 ]] || die "readiness history lost"
pass "SIGTERM -> ordered stop + backup, exit 0; new container on the same volume keeps both accounts"

# ---------------------------------------------------------------------------------------------------
step "7. Backup / restore round trip"
in_pod "$POD-2" "bash $RUNPOD/backup.sh --label ci" >/dev/null || die "backup.sh"
in_pod "$POD-2" "bash $RUNPOD/stop.sh --no-backup && bash $RUNPOD/restore.sh --latest && bash $RUNPOD/start.sh --services-only" ||
  die "stop/restore/start"
in_pod "$POD-2" "python /ci/app_check.py login $NEW_EMAIL $PASSWORD && python $APP/deployment/runpod_state.py verify --state-dir \$AI_TUTOR_STATE_DIR" ||
  die "state after restore"
in_pod "$POD-2" "bash $RUNPOD/healthcheck.sh --quick" || die "healthcheck after restore"
pass "restore --latest kept the data and the previous state in pre-restore-*"

echo
echo "SMOKE TEST PASSED ($IMAGE)"
