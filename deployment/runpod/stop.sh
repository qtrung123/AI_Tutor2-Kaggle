#!/usr/bin/env bash
# Graceful shutdown of AI Tutor inside a RunPod Pod. Run it before pressing Stop in the RunPod dashboard;
# start.sh also calls it when RunPod sends SIGTERM.
# Order: public entry (cloudflared) -> nginx -> FastAPI (in-flight requests get AI_TUTOR_STOP_TIMEOUT
# seconds) -> frontend -> Ollama, then a consistent backup of SQLite/Chroma/PDFs on the volume.
#
#   stop.sh [--no-backup] [--label NAME]
# The services can be started again without restarting the Pod: start.sh --services-only
set -Eeuo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=deployment/runpod/env.sh
source "$SCRIPT_DIR/env.sh"

do_backup=1
label="stop"
while (( $# )); do
  case "$1" in
    --no-backup) do_backup=0 ;;
    --backup) do_backup=1 ;;
    --label) label="$2"; shift ;;
    *) echo "usage: stop.sh [--no-backup] [--label NAME]" >&2; exit 2 ;;
  esac
  shift
done
log() { ai_tutor_log "$@"; }
stop_timeout="${AI_TUTOR_STOP_TIMEOUT:-30}"

mkdir -p "$AI_TUTOR_RUNTIME_DIR"
touch "$AI_TUTOR_RUNTIME_DIR/maintenance"   # the start.sh watchdog and backup loop pause

# stop_pid NAME TIMEOUT [SIGNAL]: signal the pid recorded in $AI_TUTOR_RUNTIME_DIR/NAME.pid, wait, then KILL.
# The pid file may vanish at any moment (a process removes its own on exit), so it is read defensively.
stop_pid() {
  local name="$1" timeout="$2" signal="${3:-TERM}" pid_file="$AI_TUTOR_RUNTIME_DIR/$1.pid" pid waited=0
  pid="$(cat "$pid_file" 2>/dev/null || true)"
  if [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null; then
    log "Stopping $name ($pid)"
    kill "-$signal" "$pid" 2>/dev/null || true
    while kill -0 "$pid" 2>/dev/null && (( waited < timeout * 4 )); do sleep 0.25; waited=$((waited + 1)); done
    if kill -0 "$pid" 2>/dev/null; then
      log "WARNING: $name did not exit within ${timeout}s; killing it"
      kill -KILL "$pid" 2>/dev/null || true
    fi
  fi
  rm -f "$pid_file"
}

python "$AI_TUTOR_APP_DIR/deployment/cloudflare_gateway.py" stop --runtime-dir "$AI_TUTOR_RUNTIME_DIR" || true
# QUIT = nginx graceful shutdown (finish in-flight responses); its master pid is in nginx.pid (see the template).
stop_pid nginx 10 QUIT
# Uvicorn stops accepting connections on SIGTERM and lets in-flight requests finish.
stop_pid backend "$stop_timeout"
stop_pid frontend 10
stop_pid vllm 30
stop_pid ollama 20

if (( do_backup )) && [[ -f "$AI_TUTOR_DATABASE_PATH" ]]; then
  log "Taking the final backup"
  bash "$SCRIPT_DIR/backup.sh" --label "$label" || log "WARNING: the final backup failed; the live state on the volume is unchanged"
fi
sync
log "All AI Tutor services are stopped. It is now safe to Stop the Pod in the RunPod dashboard."
log "To start them again in this Pod instead: bash $SCRIPT_DIR/start.sh --services-only"
