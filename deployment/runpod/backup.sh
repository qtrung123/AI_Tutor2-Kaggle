#!/usr/bin/env bash
# Consistent backup of the AI Tutor state (SQLite, Chroma, uploaded PDFs, benchmark JSON) to
# $AI_TUTOR_BACKUP_DIR on the volume, keeping the newest $AI_TUTOR_BACKUP_KEEP archives. Safe while the
# app runs (SQLite backup API). With AI_TUTOR_OFFSITE_KAGGLE_DATASET (+ KAGGLE_USERNAME/KAGGLE_KEY) the
# same snapshot is also uploaded as a new version of that private Kaggle Dataset (an off-pod copy).
#
#   backup.sh [--label NAME] [--no-offsite]
set -Eeuo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=deployment/runpod/env.sh
source "$SCRIPT_DIR/env.sh"

label="manual"
offsite=1
while (( $# )); do
  case "$1" in
    --label) label="$2"; shift ;;
    --no-offsite) offsite=0 ;;
    *) echo "usage: backup.sh [--label NAME] [--no-offsite]" >&2; exit 2 ;;
  esac
  shift
done

args=(backup --state-dir "$AI_TUTOR_STATE_DIR" --backup-dir "$AI_TUTOR_BACKUP_DIR"
      --keep "$AI_TUTOR_BACKUP_KEEP" --label "$label")
if (( offsite )) && [[ -n "${AI_TUTOR_OFFSITE_KAGGLE_DATASET:-}" ]]; then
  if [[ -n "${KAGGLE_USERNAME:-}" && -n "${KAGGLE_KEY:-}" ]]; then
    args+=(--kaggle-dataset "$AI_TUTOR_OFFSITE_KAGGLE_DATASET")
  else
    ai_tutor_log "WARNING: AI_TUTOR_OFFSITE_KAGGLE_DATASET is set but KAGGLE_USERNAME/KAGGLE_KEY are missing; local backup only"
  fi
fi
exec python "$AI_TUTOR_APP_DIR/deployment/runpod_state.py" "${args[@]}"
