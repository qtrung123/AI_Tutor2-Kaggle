#!/usr/bin/env bash
# RunPod container entrypoint (PID 1 is tini, this script is its child). On every Pod start it:
#   1. checks that the persistent volume is mounted at /workspace and that the state on it is readable,
#   2. starts cloudflared early (quick or named tunnel) so registration and the Workers KV update overlap
#      the model load,
#   3. runs deployment/start_kaggle.sh with RunPod paths (Ollama, Qwen/bge-m3 warmup, Chroma check,
#      incremental indexing, FastAPI :8000, Node :3000, nginx 127.0.0.1:7860), the same code path as Kaggle,
#   4. records the measured readiness in $AI_TUTOR_BENCHMARK_DIR/startup_readiness.csv,
#   5. supervises: hourly consistent backups, a health watchdog, and a graceful stop on SIGTERM.
# If startup fails, the container stays up (it does not exit and loop) so the logs can be read over SSH.
#
#   start.sh                  entrypoint (the RunPod template's container start command)
#   start.sh --services-only  (re)start the services and the tunnel in an already running Pod, then return
set -Eeuo pipefail

BOOT_STARTED="$(date +%s.%N)"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REQUESTED_OLLAMA_HOST="${OLLAMA_HOST:-}"
# shellcheck source=deployment/runpod/env.sh
source "$SCRIPT_DIR/env.sh"

MODE="supervisor"
[[ "${1:-}" == "--services-only" ]] && MODE="services-only"
# Run from an SSH / web-terminal shell, the services would share that terminal's session, and closing it
# (SIGHUP) would kill FastAPI and Ollama. A new session detaches them; --wait keeps the output and exit status.
if [[ "$MODE" == "services-only" && -z "${AI_TUTOR_DETACHED:-}" ]] && command -v setsid >/dev/null 2>&1; then
  AI_TUTOR_DETACHED=1 exec setsid --wait bash "${BASH_SOURCE[0]}" --services-only
fi

log() { ai_tutor_log "$@"; }
elapsed() { awk -v start="$1" -v end="$(date +%s.%N)" 'BEGIN { printf "%.1f", end - start }'; }

hold_for_debugging() {
  log "ERROR: $1"
  if [[ "$MODE" == "services-only" || "${AI_TUTOR_EXIT_ON_FAILURE:-0}" == "1" ]]; then exit 1; fi
  log "The container stays up so you can inspect it (SSH / web terminal): logs in $AI_TUTOR_LOG_DIR,"
  log "health: bash $SCRIPT_DIR/healthcheck.sh. Fix the cause, then: bash $SCRIPT_DIR/start.sh --services-only"
  trap 'exit 0' TERM INT
  while true; do sleep 3600 & wait $! || true; done
}

# --- 1. Volume, directories and logs ---------------------------------------------------------------
if [[ "$MODE" == "supervisor" ]]; then
  mkdir -p "$AI_TUTOR_HOME/logs"
  boot_log_dir="$AI_TUTOR_HOME/logs/boot-$(date -u +%Y%m%dT%H%M%SZ)"
  mkdir -p "$boot_log_dir"
  ln -sfn "$boot_log_dir" "$AI_TUTOR_HOME/logs/latest"
  export AI_TUTOR_LOG_DIR="$boot_log_dir"
  # Everything this script and its children print goes to the RunPod log view and to the volume.
  exec > >(tee -a "$AI_TUTOR_LOG_DIR/start.log") 2>&1
else
  export AI_TUTOR_LOG_DIR="$(readlink -f "$AI_TUTOR_LOG_DIR" 2>/dev/null || echo "$AI_TUTOR_LOG_DIR")"
  mkdir -p "$AI_TUTOR_LOG_DIR"
fi
log "AI Tutor RunPod start ($MODE) at $(date -u +%FT%TZ); pod=${RUNPOD_POD_ID:-unknown}"

volume_root="$(dirname "$AI_TUTOR_HOME")"
if [[ "${AI_TUTOR_ALLOW_EPHEMERAL:-0}" != "1" ]]; then
  if ! mountpoint -q "$volume_root" 2>/dev/null; then
    hold_for_debugging "$volume_root is not a mounted volume, so SQLite, Chroma, PDFs and models would be lost on stop. Attach a Network Volume (or a Pod Volume) at $volume_root, or set AI_TUTOR_ALLOW_EPHEMERAL=1 for a throwaway test."
  fi
fi
mkdir -p "$AI_TUTOR_DATA_DIR" "$AI_TUTOR_VECTORSTORE_DIR" "$OLLAMA_MODELS" "$AI_TUTOR_BACKUP_DIR" \
         "$AI_TUTOR_BENCHMARK_DIR" "$AI_TUTOR_RUNTIME_DIR"
rm -f "$AI_TUTOR_RUNTIME_DIR/ready.json" "$AI_TUTOR_RUNTIME_DIR/maintenance"

if [[ -n "$REQUESTED_OLLAMA_HOST" && "$REQUESTED_OLLAMA_HOST" != "$OLLAMA_HOST" ]]; then
  log "WARNING: ignoring OLLAMA_HOST=$REQUESTED_OLLAMA_HOST from the template; Ollama only listens on $OLLAMA_HOST"
fi
case "$AI_TUTOR_TUNNEL_MODE" in
  quick|named|none) ;;
  *) hold_for_debugging "AI_TUTOR_TUNNEL_MODE must be quick, named or none (got '$AI_TUTOR_TUNNEL_MODE')" ;;
esac

# --- Settings that only warn (values are never printed) --------------------------------------------
missing_google=()
for name in GOOGLE_CLIENT_ID GOOGLE_CLIENT_SECRET GOOGLE_CALENDAR_REDIRECT_URI GOOGLE_CALENDAR_TOKEN_ENCRYPTION_KEY AI_TUTOR_FRONTEND_URL; do
  [[ -n "${!name:-}" ]] || missing_google+=("$name")
done
if (( ${#missing_google[@]} )); then
  log "WARNING: Google Calendar is not configured (missing: ${missing_google[*]}); the rest of the app works."
fi
if [[ "$AI_TUTOR_TUNNEL_MODE" != "none" && -z "${AI_TUTOR_GATEWAY_URL:-}" ]]; then
  log "WARNING: AI_TUTOR_GATEWAY_URL is not set: the permanent Worker URL is not updated or verified."
fi

# --- Optional SSH (key only), the RunPod convention: PUBLIC_KEY holds the authorized key ------------
if [[ "$MODE" == "supervisor" && -n "${PUBLIC_KEY:-}" ]] && command -v sshd >/dev/null 2>&1; then
  mkdir -p /root/.ssh /run/sshd && chmod 700 /root/.ssh
  printf '%s\n' "$PUBLIC_KEY" >/root/.ssh/authorized_keys && chmod 600 /root/.ssh/authorized_keys
  ssh-keygen -A >/dev/null 2>&1 || true
  /usr/sbin/sshd -o PasswordAuthentication=no -o KbdInteractiveAuthentication=no -o PermitRootLogin=prohibit-password \
    && log "sshd started (public key authentication only)" || log "WARNING: sshd did not start"
fi

# --- State check: never start the app on a corrupted database ----------------------------------------
if [[ -f "$AI_TUTOR_DATABASE_PATH" ]]; then
  if ! python "$AI_TUTOR_APP_DIR/deployment/runpod_state.py" verify --state-dir "$AI_TUTOR_STATE_DIR"; then
    hold_for_debugging "State verification failed. Restore a backup: bash $SCRIPT_DIR/restore.sh --list"
  fi
else
  log "No database yet at $AI_TUTOR_DATABASE_PATH (new volume). Run setup.sh --from-kaggle-dataset to migrate the Kaggle state."
fi

models_present="no"
[[ -n "$(find "$OLLAMA_MODELS" -path '*/manifests/*' -type f -print -quit 2>/dev/null)" ]] && models_present="yes"
log "Models already on the volume: $models_present"
gpu_name="$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null | head -n 1 || true)"
log "GPU: ${gpu_name:-none detected}"

# --- 2. Tunnel early, 3. services --------------------------------------------------------------------
nginx_conf="$AI_TUTOR_RUNTIME_DIR/nginx.conf"
for value in "$AI_TUTOR_RUNTIME_DIR" "$AI_TUTOR_LOG_DIR"; do
  [[ "$value" =~ ^[A-Za-z0-9_./-]+$ ]] || hold_for_debugging "Unsupported characters in path: $value"
done
sed -e "s|@RUNTIME_DIR@|$AI_TUTOR_RUNTIME_DIR|g" -e "s|@LOG_DIR@|$AI_TUTOR_LOG_DIR|g" \
    -e "s|@PUBLIC_PORT@|$PUBLIC_PORT|g" -e "s|@BACKEND_PORT@|$BACKEND_PORT|g" -e "s|@FRONTEND_PORT@|$FRONTEND_PORT|g" \
    "$SCRIPT_DIR/nginx.conf.template" >"$nginx_conf"
nginx -t -c "$nginx_conf" >"$AI_TUTOR_LOG_DIR/nginx-configtest.log" 2>&1 ||
  hold_for_debugging "nginx config test failed: $(tail -n 5 "$AI_TUTOR_LOG_DIR/nginx-configtest.log")"

python "$AI_TUTOR_APP_DIR/deployment/cloudflare_gateway.py" run --mode "$AI_TUTOR_TUNNEL_MODE" \
  --target "http://127.0.0.1:$PUBLIC_PORT" --runtime-dir "$AI_TUTOR_RUNTIME_DIR" \
  --log "$AI_TUTOR_LOG_DIR/cloudflared.log" >"$AI_TUTOR_LOG_DIR/gateway.log" 2>&1 &
gateway_pid=$!

services_started="$(date +%s.%N)"
timing_file="$AI_TUTOR_RUNTIME_DIR/start_kaggle_timings.txt"
set +e
AI_TUTOR_NGINX_CONF="$nginx_conf" AI_TUTOR_RUNTIME_DIR="$AI_TUTOR_RUNTIME_DIR" \
  bash "$AI_TUTOR_APP_DIR/deployment/start_kaggle.sh" 2>&1 | tee "$AI_TUTOR_LOG_DIR/start_kaggle.log"
services_status=${PIPESTATUS[0]}
set -e
grep -E '^\[timing\] ' "$AI_TUTOR_LOG_DIR/start_kaggle.log" >"$timing_file" || true
local_ready_s="$(elapsed "$BOOT_STARTED")"

record_readiness() {
  local outcome="$1" public_s="$2" gateway_ok="$3" csv="$AI_TUTOR_BENCHMARK_DIR/startup_readiness.csv"
  local container_age
  container_age="$(ps -o etimes= -p 1 2>/dev/null | tr -d ' ' || true)"
  [[ -f "$csv" ]] || echo "timestamp_utc,pod_id,gpu,tunnel_mode,mode,models_already_on_volume,outcome,script_to_local_ready_s,script_to_public_ready_s,container_age_at_record_s,gateway_verified,log_dir" >"$csv"
  printf '%s,%s,"%s",%s,%s,%s,%s,%s,%s,%s,%s,%s\n' "$(date -u +%FT%TZ)" "${RUNPOD_POD_ID:-}" "${gpu_name//\"/}" \
    "$AI_TUTOR_TUNNEL_MODE" "$MODE" "$models_present" "$outcome" "$local_ready_s" "$public_s" "${container_age:-}" \
    "$gateway_ok" "$AI_TUTOR_LOG_DIR" >>"$csv"
}

if (( services_status != 0 )); then
  record_readiness "failed" "" "false"
  hold_for_debugging "deployment/start_kaggle.sh failed (exit $services_status); see $AI_TUTOR_LOG_DIR/start_kaggle.log"
fi
log "Local app ready ${local_ready_s}s after this script started (services: $(elapsed "$services_started")s)."

gateway_status=0
wait "$gateway_pid" || gateway_status=$?
cat "$AI_TUTOR_LOG_DIR/gateway.log" || true
public_ready_s="$(elapsed "$BOOT_STARTED")"
gateway_ok="$(python -c 'import json,sys; s=json.load(open(sys.argv[1])); print(str(bool(s.get("gateway_health_ok"))).lower())' \
  "$AI_TUTOR_RUNTIME_DIR/gateway.json" 2>/dev/null || echo false)"
if [[ "$AI_TUTOR_TUNNEL_MODE" == "none" ]]; then
  record_readiness "ready-no-tunnel" "" "false"
  log "AI_TUTOR_TUNNEL_MODE=none: no public entry point; the app is reachable only inside the Pod."
elif (( gateway_status == 0 )); then
  record_readiness "ready" "$public_ready_s" "$gateway_ok"
  log "Public entry verified ${public_ready_s}s after this script started (Worker verified: $gateway_ok)."
else
  record_readiness "local-only" "" "$gateway_ok"
  log "WARNING: the app runs locally but the public URL was not verified (see $AI_TUTOR_LOG_DIR/gateway.log)."
fi
python - "$AI_TUTOR_RUNTIME_DIR/ready.json" "$local_ready_s" "$public_ready_s" "$gateway_status" "$AI_TUTOR_TUNNEL_MODE" <<'PY'
import json, sys, time
path, local_s, public_s, gateway_status, tunnel_mode = sys.argv[1:]
json.dump({"ready_at": time.time(), "local_ready_s": float(local_s), "public_ready_s": float(public_s),
           "tunnel_mode": tunnel_mode, "public_verified": gateway_status == "0" and tunnel_mode != "none"},
          open(path, "w"), indent=2)
PY
log "Measured readiness is in $AI_TUTOR_BENCHMARK_DIR/startup_readiness.csv (time before this script, e.g. the image pull, is not included)."

[[ "$MODE" == "services-only" ]] && exit 0

# --- 5. Supervision ------------------------------------------------------------------------------------
shutting_down=0
graceful_shutdown() {
  (( shutting_down )) && return
  shutting_down=1
  log "SIGTERM: stopping services gracefully"
  local backup_flag="--backup"
  [[ "${AI_TUTOR_BACKUP_ON_SIGTERM:-1}" == "1" ]] || backup_flag="--no-backup"
  bash "$SCRIPT_DIR/stop.sh" "$backup_flag" --label sigterm || true
  exit 0
}
trap graceful_shutdown TERM INT

run_backup() {
  [[ -f "$AI_TUTOR_DATABASE_PATH" ]] || return 0
  [[ -f "$AI_TUTOR_RUNTIME_DIR/maintenance" ]] && return 0
  # In the background + wait, so a SIGTERM during a backup is handled at once (bash defers traps
  # while a foreground command runs).
  bash "$SCRIPT_DIR/backup.sh" --label "$1" >>"$AI_TUTOR_LOG_DIR/backup.log" 2>&1 &
  wait $! || log "WARNING: backup failed or was interrupted (see $AI_TUTOR_LOG_DIR/backup.log)"
}

run_backup boot
last_backup="$(date +%s)"
last_health="ok"
while true; do
  sleep 60 & wait $! || true
  if [[ ! -f "$AI_TUTOR_RUNTIME_DIR/maintenance" ]]; then
    if curl -fsS --max-time 10 "http://127.0.0.1:$PUBLIC_PORT/api/health" >/dev/null 2>&1; then health="ok"; else health="failing"; fi
    if [[ "$health" != "$last_health" ]]; then
      log "Health changed: $last_health -> $health (details: bash $SCRIPT_DIR/healthcheck.sh)"
      last_health="$health"
    fi
  fi
  if (( $(date +%s) - last_backup >= AI_TUTOR_BACKUP_INTERVAL_MINUTES * 60 )); then
    run_backup periodic
    last_backup="$(date +%s)"
  fi
done
