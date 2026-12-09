#!/usr/bin/env bash
# One-time preparation of a new persistent volume, run inside a Pod that uses this image and has the
# volume attached (SSH / web terminal). It is idempotent and never overwrites existing user state.
#   1. creates the volume layout ($AI_TUTOR_HOME, see env.sh),
#   2. optionally migrates the Kaggle state (data/ + vectorstore/) from the private Kaggle Dataset, or from
#      a backup archive, only while the app is stopped (stop.sh) and only into a volume without accounts
#      (the empty database of the first boot does not count) unless --force; replaced state is kept aside,
#   3. downloads the models into $OLLAMA_MODELS once, so later boots never download anything:
#      Qwen 2.5 7B Q4_K_M (Hugging Face GGUF), bge-m3, qwen2.5vl:3b (Vision, optional); --with-gemma adds
#      gemma3:12b (otherwise it is still pulled lazily the first time a user selects it).
#
#   setup.sh [--from-kaggle-dataset OWNER/SLUG | --from-archive PATH] [--force] [--with-gemma] [--skip-models]
set -Eeuo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=deployment/runpod/env.sh
source "$SCRIPT_DIR/env.sh"
log() { ai_tutor_log "$@"; }

kaggle_slug="" archive="" force=0 with_gemma=0 skip_models=0
while (( $# )); do
  case "$1" in
    --from-kaggle-dataset) kaggle_slug="$2"; shift ;;
    --from-archive) archive="$2"; shift ;;
    --force) force=1 ;;
    --with-gemma) with_gemma=1 ;;
    --skip-models) skip_models=1 ;;
    *) sed -n '2,12p' "${BASH_SOURCE[0]}"; exit 2 ;;
  esac
  shift
done

mountpoint -q "$(dirname "$AI_TUTOR_HOME")" || [[ "${AI_TUTOR_ALLOW_EPHEMERAL:-0}" == "1" ]] ||
  { log "ERROR: $(dirname "$AI_TUTOR_HOME") is not a mounted volume"; exit 1; }
mkdir -p "$AI_TUTOR_DATA_DIR" "$AI_TUTOR_VECTORSTORE_DIR" "$OLLAMA_MODELS" "$AI_TUTOR_BACKUP_DIR" \
         "$AI_TUTOR_BENCHMARK_DIR" "$AI_TUTOR_HOME/logs" "$AI_TUTOR_RUNTIME_DIR"
log "Volume layout ready under $AI_TUTOR_HOME"

# --- 2. State migration --------------------------------------------------------------------------
if [[ -n "$kaggle_slug" || -n "$archive" ]]; then
  # The app creates an empty database on its first boot; only accounts count as existing state.
  accounts="$(python "$AI_TUTOR_APP_DIR/deployment/runpod_state.py" users --database "$AI_TUTOR_DATABASE_PATH")"
  if curl -fsS --max-time 3 "http://127.0.0.1:$BACKEND_PORT/api/health" >/dev/null 2>&1; then
    log "ERROR: the app is running. Run: bash $SCRIPT_DIR/stop.sh --no-backup   then this command again."
    exit 1
  elif (( accounts > 0 && force == 0 )); then
    log "The volume already holds $accounts account(s); not migrating. Use --force to replace it (the current state is kept in pre-restore-*)."
  elif [[ -n "$kaggle_slug" ]]; then
    bash "$SCRIPT_DIR/restore.sh" --from-kaggle-dataset "$kaggle_slug"
  else
    bash "$SCRIPT_DIR/restore.sh" --archive "$archive"
  fi
fi

# --- 3. Models ---------------------------------------------------------------------------------------
if (( skip_models )); then
  log "Skipping model downloads (--skip-models)"
else
  own_ollama=""
  if ! curl -fsS --max-time 3 "$OLLAMA_HOST/api/tags" >/dev/null 2>&1; then
    log "Starting a temporary Ollama server (models go to $OLLAMA_MODELS)"
    ollama serve >"$AI_TUTOR_HOME/logs/setup-ollama.log" 2>&1 &
    own_ollama=$!
    trap '[[ -n "$own_ollama" ]] && kill "$own_ollama" 2>/dev/null || true' EXIT
    for _ in $(seq 1 60); do curl -fsS --max-time 3 "$OLLAMA_HOST/api/tags" >/dev/null 2>&1 && break; sleep 1; done
  fi
  has_model() {
    local names
    names="$(ollama list 2>/dev/null | awk 'NR > 1 {print $1}')" || return 1
    grep -Fxq "$1" <<<"$names" || grep -Fxq "$1:latest" <<<"$names"
  }
  pull() {  # same Hugging Face workaround as pull_model in deployment/start_kaggle.sh
    local model="$1"
    if has_model "$model"; then log "Already on the volume: $model"; return 0; fi
    log "Pulling $model"
    if [[ "$model" == hf.co/* ]]; then
      ollama pull --insecure "$model" || ollama pull "$model"
    else
      ollama pull "$model"
    fi
    has_model "$model" || { log "ERROR: $model is still missing after the pull"; return 1; }
  }
  pull "$OLLAMA_CHAT_MODEL"
  pull "$OLLAMA_EMBEDDING_MODEL"
  if [[ "$AI_TUTOR_VISION" != "off" ]]; then
    pull "$AI_TUTOR_VISION_MODEL" || log "WARNING: Vision model unavailable; PDF figures use OCR only"
  fi
  if (( with_gemma )); then pull "${OLLAMA_GEMMA3_12B_MODEL:-gemma3:12b-it-q4_K_M}"; fi
  ollama list
fi

# --- Summary -----------------------------------------------------------------------------------------
if [[ -f "$AI_TUTOR_DATABASE_PATH" ]]; then
  python "$AI_TUTOR_APP_DIR/deployment/runpod_state.py" verify --state-dir "$AI_TUTOR_STATE_DIR"
  (cd "$AI_TUTOR_APP_DIR" && python -m deployment.db_status) || true
fi
du -sh "$AI_TUTOR_STATE_DIR" "$OLLAMA_MODELS" 2>/dev/null || true
df -h "$AI_TUTOR_HOME" | tail -n 1
log "Setup finished. Next: restart the Pod (or run start.sh --services-only) and check healthcheck.sh."
