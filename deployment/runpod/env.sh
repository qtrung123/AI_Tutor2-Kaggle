# shellcheck shell=bash
# Shared settings for every deployment/runpod/*.sh script. Source it; it never prints a secret.
#
# Layout (the persistent volume is mounted at /workspace for both a Network Volume and a Pod Volume):
#   $AI_TUTOR_HOME/state/data/         SQLite conversations.db, uploaded PDFs (users/<id>/), benchmark JSON
#   $AI_TUTOR_HOME/state/vectorstore/  Chroma + .embedding_model marker
#   $AI_TUTOR_HOME/ollama/models/      OLLAMA_MODELS (Qwen 2.5 7B, bge-m3, qwen2.5vl:3b, lazy Gemma)
#   $AI_TUTOR_HOME/backups/            consistent state archives (deployment/runpod_state.py)
#   $AI_TUTOR_HOME/benchmarks/         Chapter 5 startup/readiness and request-path measurements
#   $AI_TUTOR_HOME/logs/boot-<ts>/     service logs of each boot (logs/latest points at the newest)
# PIDs and other per-boot runtime files live on the container disk ($AI_TUTOR_RUNTIME_DIR), which RunPod
# wipes on every stop, so a replacement Pod never sees stale PIDs.

# Shells opened over SSH or the web terminal do not always inherit the container environment that
# RunPod gives PID 1 (template variables and RunPod Secrets). Import only the names this deployment
# uses, and only when the current shell does not already define them.
_ai_tutor_import_container_env() {
  local entry name
  [[ -r /proc/1/environ ]] || return 0
  while IFS= read -r -d '' entry; do
    name="${entry%%=*}"
    case "$name" in
      AI_TUTOR_*|OLLAMA_*|LLM_BACKEND|GOOGLE_CLIENT_ID|GOOGLE_CLIENT_SECRET|GOOGLE_CALENDAR_*|\
      CLOUDFLARE_*|KAGGLE_USERNAME|KAGGLE_KEY|RUNPOD_*|PUBLIC_KEY|BACKEND_PORT|FRONTEND_PORT|PUBLIC_PORT) ;;
      *) continue ;;
    esac
    [[ "$name" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || continue
    [[ -n "${!name+x}" ]] || export "$entry"
  done </proc/1/environ
}
_ai_tutor_import_container_env

export AI_TUTOR_HOME="${AI_TUTOR_HOME:-/workspace/ai-tutor}"
export AI_TUTOR_APP_DIR="${AI_TUTOR_APP_DIR:-/opt/ai-tutor/app}"
export PROJECT_ROOT="$AI_TUTOR_APP_DIR"
export AI_TUTOR_STATE_DIR="${AI_TUTOR_STATE_DIR:-$AI_TUTOR_HOME/state}"
export AI_TUTOR_DATA_DIR="${AI_TUTOR_DATA_DIR:-$AI_TUTOR_STATE_DIR/data}"
export AI_TUTOR_VECTORSTORE_DIR="${AI_TUTOR_VECTORSTORE_DIR:-$AI_TUTOR_STATE_DIR/vectorstore}"
export AI_TUTOR_DATABASE_PATH="${AI_TUTOR_DATABASE_PATH:-$AI_TUTOR_DATA_DIR/conversations.db}"
# Chroma may only be moved aside/rebuilt below this directory (see prepare_kaggle_chroma).
export AI_TUTOR_MANAGED_STATE_ROOT="${AI_TUTOR_MANAGED_STATE_ROOT:-$AI_TUTOR_STATE_DIR}"
export OLLAMA_MODELS="${OLLAMA_MODELS:-$AI_TUTOR_HOME/ollama/models}"
export AI_TUTOR_BACKUP_DIR="${AI_TUTOR_BACKUP_DIR:-$AI_TUTOR_HOME/backups}"
export AI_TUTOR_BENCHMARK_DIR="${AI_TUTOR_BENCHMARK_DIR:-$AI_TUTOR_HOME/benchmarks}"
export AI_TUTOR_RUNTIME_DIR="${AI_TUTOR_RUNTIME_DIR:-/run/ai-tutor}"
# start.sh creates logs/boot-<timestamp>/ for each boot and points logs/latest at it.
export AI_TUTOR_LOG_DIR="${AI_TUTOR_LOG_DIR:-$AI_TUTOR_HOME/logs/latest}"
export AI_TUTOR_BACKUP_INTERVAL_MINUTES="${AI_TUTOR_BACKUP_INTERVAL_MINUTES:-60}"
export AI_TUTOR_BACKUP_KEEP="${AI_TUTOR_BACKUP_KEEP:-14}"

export BACKEND_PORT="${BACKEND_PORT:-8000}"
export FRONTEND_PORT="${FRONTEND_PORT:-3000}"
export PUBLIC_PORT="${PUBLIC_PORT:-7860}"

# Same model configuration as kaggle_run_ollama_cloudflare.ipynb, so health checks, saved quizzes and
# the Chroma embedding marker stay compatible with the migrated Kaggle state.
export LLM_BACKEND="${LLM_BACKEND:-ollama}"
export OLLAMA_CHAT_MODEL="${OLLAMA_CHAT_MODEL:-hf.co/bartowski/Qwen2.5-7B-Instruct-GGUF:Q4_K_M}"
export OLLAMA_DEFAULT_GENERATION_MODEL="${OLLAMA_DEFAULT_GENERATION_MODEL:-qwen-2.5-7b}"
export OLLAMA_GENERATION_MODELS="${OLLAMA_GENERATION_MODELS:-qwen-2.5-7b}"
export OLLAMA_EMBEDDING_MODEL="${OLLAMA_EMBEDDING_MODEL:-bge-m3}"
export AI_TUTOR_VISION="${AI_TUTOR_VISION:-auto}"
export AI_TUTOR_VISION_MODEL="${AI_TUTOR_VISION_MODEL:-qwen2.5vl:3b}"
export PRELOAD_ALL_MODELS="${PRELOAD_ALL_MODELS:-false}"
export REBUILD_CHROMA_ON_EMBEDDING_CHANGE="${REBUILD_CHROMA_ON_EMBEDDING_CHANGE:-1}"
export QUIZ_GENERATION_RETRY_LIMIT="${QUIZ_GENERATION_RETRY_LIMIT:-3}"
# SQLite mode (profile A), exactly like the active Kaggle notebook; the volume replaces the Dataset.
export AI_TUTOR_ALLOW_SQLITE="${AI_TUTOR_ALLOW_SQLITE:-1}"
# The browser only reaches the app over HTTPS (Cloudflare), so the session cookie can be Secure.
# Browsers also accept Secure cookies on http://localhost (an SSH port forward).
export AI_TUTOR_AUTH_COOKIE_SECURE="${AI_TUTOR_AUTH_COOKIE_SECURE:-true}"

# Public entry: quick = Cloudflare Quick Tunnel + Workers KV update (same as Kaggle, keeps the Worker URL);
# named = Cloudflare Named Tunnel (CLOUDFLARE_TUNNEL_TOKEN), optionally also pointing the Worker at it;
# none = no tunnel (debug through an SSH port forward to 127.0.0.1:$PUBLIC_PORT).
export AI_TUTOR_TUNNEL_MODE="${AI_TUTOR_TUNNEL_MODE:-quick}"

# Ollama, the backend and the frontend must never listen beyond loopback.
export OLLAMA_HOST="http://127.0.0.1:11434"

if [[ -d /opt/ai-tutor/venv/bin ]]; then
  case ":$PATH:" in
    *:/opt/ai-tutor/venv/bin:*) ;;   # already there (the image's PATH); keep the caller's order
    *) export PATH="/opt/ai-tutor/venv/bin:$PATH" ;;
  esac
fi

ai_tutor_log() { printf '[ai-tutor-runpod] %s\n' "$*"; }
ai_tutor_now() { date +%s.%N; }
