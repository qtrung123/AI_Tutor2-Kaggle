#!/usr/bin/env bash
# Restore the AI Tutor state from a backup archive on the volume or from a private Kaggle Dataset (the
# Kaggle -> RunPod migration). The services must be stopped first (stop.sh); the current data/ and
# vectorstore/ are moved to $AI_TUTOR_STATE_DIR/pre-restore-<timestamp>/, never deleted, and a backup
# that fails SQLite quick_check is refused.
#
#   restore.sh --list
#   restore.sh --latest
#   restore.sh --archive /workspace/ai-tutor/backups/ai-tutor-state-<ts>.tar.gz
#   restore.sh --from-kaggle-dataset <owner>/<slug>      (needs KAGGLE_USERNAME / KAGGLE_KEY)
# Afterwards: bash deployment/runpod/start.sh --services-only
set -Eeuo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=deployment/runpod/env.sh
source "$SCRIPT_DIR/env.sh"
state_tool=(python "$AI_TUTOR_APP_DIR/deployment/runpod_state.py")

case "${1:-}" in
  --list)
    exec "${state_tool[@]}" list --backup-dir "$AI_TUTOR_BACKUP_DIR" ;;
  --latest)
    latest="$("${state_tool[@]}" list --backup-dir "$AI_TUTOR_BACKUP_DIR" | tail -n 1 | awk '{print $NF}')"
    [[ -n "$latest" ]] || { ai_tutor_log "No backup in $AI_TUTOR_BACKUP_DIR"; exit 1; }
    ai_tutor_log "Restoring $latest"
    exec "${state_tool[@]}" restore --state-dir "$AI_TUTOR_STATE_DIR" --archive "$latest" --backend-port "$BACKEND_PORT" ;;
  --archive)
    [[ -n "${2:-}" ]] || { echo "usage: restore.sh --archive PATH" >&2; exit 2; }
    exec "${state_tool[@]}" restore --state-dir "$AI_TUTOR_STATE_DIR" --archive "$2" --backend-port "$BACKEND_PORT" ;;
  --from-kaggle-dataset)
    [[ -n "${2:-}" ]] || { echo "usage: restore.sh --from-kaggle-dataset OWNER/SLUG" >&2; exit 2; }
    [[ -n "${KAGGLE_USERNAME:-}" && -n "${KAGGLE_KEY:-}" ]] || { ai_tutor_log "KAGGLE_USERNAME and KAGGLE_KEY are required"; exit 1; }
    exec "${state_tool[@]}" restore --state-dir "$AI_TUTOR_STATE_DIR" --kaggle-dataset "$2" --backend-port "$BACKEND_PORT" ;;
  *)
    sed -n '2,11p' "${BASH_SOURCE[0]}"; exit 2 ;;
esac
