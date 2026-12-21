#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
LOG_DIR="${AI_TUTOR_LOG_DIR:-/kaggle/working/ai-tutor-logs}"
RUNTIME_DIR="${AI_TUTOR_RUNTIME_DIR:-/kaggle/working/ai-tutor-runtime}"
BACKEND_PORT="${BACKEND_PORT:-8000}"
FRONTEND_PORT="${FRONTEND_PORT:-3000}"
PUBLIC_PORT="${PUBLIC_PORT:-7860}"
OLLAMA_HOST="${OLLAMA_HOST:-http://127.0.0.1:11434}"
OLLAMA_CHAT_MODEL="${OLLAMA_CHAT_MODEL:-hf.co/bartowski/Qwen2.5-7B-Instruct-GGUF:Q4_K_M}"
# Configured but lazy: pulled on demand (see /api/models/{id}/prepare) the first time a user
# actually selects and uses it, never pulled or warmed here at startup. An official Ollama library
# reference, not Hugging Face GGUF. (DeepSeek and GLM are temporarily inactive: not configured here.)
OLLAMA_GEMMA3_12B_MODEL="${OLLAMA_GEMMA3_12B_MODEL:-gemma3:12b-it-q4_K_M}"
# Thesis-evaluation models: lazy too, official Ollama library references.
OLLAMA_LLAMA31_8B_MODEL="${OLLAMA_LLAMA31_8B_MODEL:-llama3.1:8b-instruct-q4_K_M}"
OLLAMA_MISTRAL_7B_MODEL="${OLLAMA_MISTRAL_7B_MODEL:-mistral:7b-instruct-v0.3-q4_K_M}"
OLLAMA_PHI35_MINI_MODEL="${OLLAMA_PHI35_MINI_MODEL:-phi3.5:3.8b-mini-instruct-q4_K_M}"
OLLAMA_GENERATION_MODELS="${OLLAMA_GENERATION_MODELS:-}"
# Chat backend: "ollama" (default) or "vllm" (Qwen 2.5 7B on a local vLLM server, see
# deployment/start_vllm.sh). With vllm, Ollama only serves embeddings and only Qwen is offered.
LLM_BACKEND="${LLM_BACKEND:-ollama}"
VLLM_PORT="${VLLM_PORT:-8001}"
VLLM_BASE_URL="${VLLM_BASE_URL:-http://127.0.0.1:$VLLM_PORT/v1}"
if [[ "$LLM_BACKEND" == "vllm" ]]; then
  OLLAMA_GENERATION_MODELS="qwen-2.5-7b"
else
  # Repairs the app-level model allowlist only (which models the Study Session selector offers and
  # resolves) - it does not affect what gets pulled or warmed at startup, which is Qwen alone below.
  for required_model_id in qwen-2.5-7b gemma3-12b llama3.1-8b mistral-7b phi3.5-mini; do
    case ",$OLLAMA_GENERATION_MODELS," in
      *",$required_model_id,"*) ;;
      *) OLLAMA_GENERATION_MODELS="${OLLAMA_GENERATION_MODELS:+$OLLAMA_GENERATION_MODELS,}$required_model_id" ;;
    esac
  done
fi
DEFAULT_MODEL="${OLLAMA_DEFAULT_GENERATION_MODEL:-qwen-2.5-7b}"
QUIZ_DEFAULT_MODEL="${OLLAMA_QUIZ_DEFAULT_GENERATION_MODEL:-qwen-2.5-7b}"
# Only consulted when PRELOAD_ALL_MODELS=true (benchmarking): every configured model, pulled once
# up front instead of lazily. Startup itself only ever pulls/warms $OLLAMA_CHAT_MODEL.
AVAILABLE_MODELS="${AVAILABLE_MODELS:-$OLLAMA_CHAT_MODEL,$OLLAMA_GEMMA3_12B_MODEL,$OLLAMA_LLAMA31_8B_MODEL,$OLLAMA_MISTRAL_7B_MODEL,$OLLAMA_PHI35_MINI_MODEL}"
PRELOAD_ALL_MODELS="${PRELOAD_ALL_MODELS:-false}"
OLLAMA_EMBEDDING_MODEL="${OLLAMA_EMBEDDING_MODEL:-bge-m3}"
GGUF_MODEL_PATH="${GGUF_MODEL_PATH:-}"
RECREATE_OLLAMA_MODEL="${RECREATE_OLLAMA_MODEL:-0}"
REBUILD_CHROMA_ON_EMBEDDING_CHANGE="${REBUILD_CHROMA_ON_EMBEDDING_CHANGE:-1}"
# Host-specific paths. The defaults are the Kaggle ones (the Colab notebook reuses /kaggle/working);
# another host can point them elsewhere. The Chroma rebuild (which moves the vector store
# aside) only ever runs below AI_TUTOR_MANAGED_STATE_ROOT.
NGINX_CONF="${AI_TUTOR_NGINX_CONF:-$PROJECT_ROOT/deployment/nginx.kaggle.conf}"
MANAGED_STATE_ROOT="${AI_TUTOR_MANAGED_STATE_ROOT:-/kaggle/working}"

export PROJECT_ROOT BACKEND_PORT FRONTEND_PORT PUBLIC_PORT OLLAMA_HOST
export LLM_BACKEND VLLM_PORT VLLM_BASE_URL
export OLLAMA_CHAT_MODEL OLLAMA_GEMMA3_12B_MODEL OLLAMA_LLAMA31_8B_MODEL OLLAMA_MISTRAL_7B_MODEL OLLAMA_PHI35_MINI_MODEL
export OLLAMA_GENERATION_MODELS OLLAMA_DEFAULT_GENERATION_MODEL="$DEFAULT_MODEL"
export OLLAMA_QUIZ_DEFAULT_GENERATION_MODEL="$QUIZ_DEFAULT_MODEL" OLLAMA_EMBEDDING_MODEL
export AI_TUTOR_DATA_DIR="${AI_TUTOR_DATA_DIR:-$PROJECT_ROOT/data}"
export AI_TUTOR_VECTORSTORE_DIR="${AI_TUTOR_VECTORSTORE_DIR:-$PROJECT_ROOT/vectorstore}"
export AI_TUTOR_DATABASE_PATH="${AI_TUTOR_DATABASE_PATH:-$AI_TUTOR_DATA_DIR/conversations.db}"
export QUIZ_GENERATION_RETRY_LIMIT="${QUIZ_GENERATION_RETRY_LIMIT:-3}"
# Chat context window and model residency (defaults mirror config.py). The warmup below loads Qwen
# with exactly this num_ctx and keep_alive, so the first Chat/Quiz request finds it loaded instead of
# paying a cold load. OLLAMA_KEEP_ALIVE makes the same residency Ollama's default for calls that
# set none (Summary, Flashcards, embeddings). On a 15 GB T4, Qwen 2.5 7B Q4_K_M with a 16k window
# (~4.7 GB weights + ~0.9 GB KV cache + buffers) and bge-m3 (~1.2 GB) stay well within VRAM; an
# idle resident model is still evicted by Ollama when a larger one (e.g. Gemma 12B) needs the room.
export AI_TUTOR_CHAT_NUM_CTX="${AI_TUTOR_CHAT_NUM_CTX:-16384}"
export AI_TUTOR_GENERATION_KEEP_ALIVE="${AI_TUTOR_GENERATION_KEEP_ALIVE:-30m}"
export OLLAMA_KEEP_ALIVE="${OLLAMA_KEEP_ALIVE:-$AI_TUTOR_GENERATION_KEEP_ALIVE}"
# One generation model resident at a time (sequential switching): two of the 4-12B generation models
# plus bge-m3 do not reliably fit a 15 GB T4, so the first request for another model unloads the
# previous one (never bge-m3 or Vision); see backend/model_registry.release_other_generation_models.
# Set false on a larger GPU to let Ollama keep several models loaded.
export AI_TUTOR_EXCLUSIVE_GENERATION_MODEL="${AI_TUTOR_EXCLUSIVE_GENERATION_MODEL:-true}"
# Vision AI for PDF figures (backend/vision_service.py): auto = only with a GPU, on, or off. It is
# optional: without it, figures are still indexed through OCR. The backend sends one figure at a time
# and sets a short keep_alive (AI_TUTOR_VISION_KEEP_ALIVE), so on a T4 the ~3.2 GB model only sits next
# to Qwen and bge-m3 during a burst of figures. vLLM reserves most of the GPU, so auto means off there.
AI_TUTOR_VISION="${AI_TUTOR_VISION:-auto}"
AI_TUTOR_VISION="${AI_TUTOR_VISION,,}"
if [[ "$LLM_BACKEND" == "vllm" && "$AI_TUTOR_VISION" == "auto" ]]; then
  AI_TUTOR_VISION="off"
fi
export AI_TUTOR_VISION
export AI_TUTOR_VISION_MODEL="${AI_TUTOR_VISION_MODEL:-qwen2.5vl:3b}"

mkdir -p "$LOG_DIR" "$RUNTIME_DIR" "$AI_TUTOR_DATA_DIR" "$AI_TUTOR_VECTORSTORE_DIR"

log() { printf '[ai-tutor] %s\n' "$*"; }
tail_log() { [[ -f "$1" ]] && tail -n 80 "$1" >&2 || true; }
# PID of the background chat warmup (see start_model_warmup); every failure path stops it, so no
# request outlives a failed startup.
CHAT_WARMUP_PID=""
stop_chat_warmup() {
  [[ -n "$CHAT_WARMUP_PID" ]] || return 0
  pkill -TERM -P "$CHAT_WARMUP_PID" 2>/dev/null || true
  kill "$CHAT_WARMUP_PID" 2>/dev/null || true
  CHAT_WARMUP_PID=""
}
# PID of the background Vision pull (see start_vision_pull) and of the warmup samplers (see
# start_warmup_diagnostics): stopped on every failure path too, so nothing outlives a failed startup.
VISION_PULL_PID=""
stop_vision_pull() {
  [[ -n "$VISION_PULL_PID" ]] || return 0
  pkill -TERM -P "$VISION_PULL_PID" 2>/dev/null || true
  kill "$VISION_PULL_PID" 2>/dev/null || true
  VISION_PULL_PID=""
}
WARMUP_SAMPLER_PIDS=""
stop_warmup_samplers() {
  local pid
  for pid in $WARMUP_SAMPLER_PIDS; do kill "$pid" 2>/dev/null || true; done
  WARMUP_SAMPLER_PIDS=""
}
fail() { log "ERROR: $1"; [[ $# -lt 2 ]] || tail_log "$2"; stop_vision_pull; stop_warmup_samplers; stop_chat_warmup; exit 1; }
# "[timing] <stage>: <seconds>s" lines are parsed by the notebook into its startup timing table.
now() { date +%s.%N; }
log_timing() { awk -v stage="$1" -v start="$2" -v end="$(now)" 'BEGIN { printf "[timing] %s: %.1fs\n", stage, end - start }'; }

stage_started="$(now)"

# Kaggle is compute only. Accounts and app data live in external PostgreSQL (DATABASE_URL), document
# vectors in the same database (pgvector) and original uploads in a private Supabase Storage bucket
# (SUPABASE_URL + SUPABASE_SERVICE_ROLE_KEY). Each value comes from the environment or, on Kaggle,
# from the Kaggle Secret of the same name. Values are never printed.
resolve_secret() {
  local name="$1" value
  if [[ -n "${!name:-}" ]]; then
    log "$name provided by the environment"
    return
  fi
  value="$(python - "$name" 2>/dev/null <<'PY' || true
import sys
try:
    from kaggle_secrets import UserSecretsClient
    print(UserSecretsClient().get_secret(sys.argv[1]) or "", end="")
except Exception:
    pass
PY
)"
  if [[ -n "$value" ]]; then
    export "$name=$value"
    log "$name loaded from Kaggle Secrets"
  fi
}

# AI_TUTOR_ALLOW_SQLITE=1 is SQLite mode: local SQLite only, no PostgreSQL/Supabase secrets needed,
# even when a DATABASE_URL secret is attached to the notebook.
if [[ "${AI_TUTOR_ALLOW_SQLITE:-0}" == "1" ]]; then
  unset DATABASE_URL
else
  resolve_secret DATABASE_URL
fi
if [[ -z "${DATABASE_URL:-}" ]]; then
  [[ "${AI_TUTOR_ALLOW_SQLITE:-0}" == "1" ]] ||
    fail "DATABASE_URL is not set. Add the Kaggle Secret DATABASE_URL and attach it to this notebook (or set AI_TUTOR_ALLOW_SQLITE=1 to run on temporary local SQLite)."
  log "SQLite mode: using local SQLite at $AI_TUTOR_DATABASE_PATH (PostgreSQL/Supabase not used)."
  log "WARNING: accounts, uploads and saved data are lost when this Kaggle session ends unless the notebook's state Dataset snapshot saves data/ and vectorstore/."
else
  resolve_secret SUPABASE_URL
  resolve_secret SUPABASE_SERVICE_ROLE_KEY
  if [[ "${AI_TUTOR_DOCUMENT_STORAGE:-supabase}" != "local" ]] &&
     [[ -z "${SUPABASE_URL:-}" || -z "${SUPABASE_SERVICE_ROLE_KEY:-}" ]]; then
    fail "SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY are required so uploaded documents survive a Kaggle reset. Add both Kaggle Secrets and attach them to this notebook."
  fi
fi
# Connection, schema (incl. pgvector), private bucket and Data API lock-down; fails clearly.
db_status="$(cd "$PROJECT_ROOT" && python -m backend.durable_setup 2>&1)" || fail "Durable storage check failed: $db_status"
while IFS= read -r line; do log "$line"; done <<<"$db_status"
log_timing "secrets + durable storage check" "$stage_started"

on_error() {
  local exit_code=$?
  log "Command failed at line $1 (exit $exit_code)."
  for file in ollama vllm backend frontend nginx; do tail_log "$LOG_DIR/$file.log"; done
  stop_vision_pull
  stop_warmup_samplers
  stop_chat_warmup
  exit "$exit_code"
}
trap 'on_error $LINENO' ERR

if ! command -v ollama >/dev/null 2>&1; then
  log "Ollama is missing; installing it once"
  curl -fsSL https://ollama.com/install.sh | sh
else
  log "Ollama is already installed"
fi

stop_pid() {
  local name="$1" pid_file="$RUNTIME_DIR/$1.pid"
  if [[ -s "$pid_file" ]]; then
    local pid
    pid="$(cat "$pid_file")"
    if kill -0 "$pid" 2>/dev/null; then
      log "Stopping old $name process ($pid)"
      kill "$pid" 2>/dev/null || true
      for _ in {1..20}; do kill -0 "$pid" 2>/dev/null || break; sleep 0.25; done
      kill -9 "$pid" 2>/dev/null || true
    fi
    rm -f "$pid_file"
  fi
}

wait_http() {
  local name="$1" url="$2" timeout="$3" log_file="$4" start
  start="$(date +%s)"
  until curl --fail --silent --show-error --max-time 3 "$url" >/dev/null 2>&1; do
    if (( $(date +%s) - start >= timeout )); then fail "$name did not become ready: $url" "$log_file"; fi
    sleep 1
  done
  log "$name is ready"
}

ollama_has_model() {
  # Read the list once into a variable: `awk | grep -q` under `set -o pipefail` can report failure
  # (SIGPIPE) when grep exits at the first match, which would wrongly trigger a second pull.
  local names
  names="$(ollama list 2>/dev/null | awk 'NR > 1 {print $1}')" || return 1
  grep -Fxq "$1" <<<"$names" || grep -Fxq "$1:latest" <<<"$names"
}

# Pull one model into Ollama (callers only pull when ollama_has_model is false).
# Ollama 0.34.x refuses the redirect from the Hugging Face registry to its CDN
# ("blocked redirect to a different host", e.g. us.aws.cdn.hf.co), so hf.co/* models are pulled
# with --insecure first and, if that also fails, with a plain pull. --insecure is used only for
# hf.co/* models, never for the registry.ollama.ai models (e.g. the embedding model).
# The optional second argument gives a parallel pull its own log instead of the shared ollama.log.
pull_model() {
  local model="$1" pull_log="${2:-$LOG_DIR/ollama.log}" started
  started="$(now)"
  if [[ "$model" == hf.co/* ]]; then
    if ! ollama pull --insecure "$model" >>"$pull_log" 2>&1; then
      log "ollama pull --insecure failed for $model; retrying without --insecure"
      ollama pull "$model" >>"$pull_log" 2>&1 ||
        fail "Could not pull Hugging Face model '$model' (tried --insecure and a plain pull)." "$pull_log"
    fi
  else
    ollama pull "$model" >>"$pull_log" 2>&1 || fail "Could not pull model '$model'." "$pull_log"
  fi
  ollama_has_model "$model" || fail "Model '$model' is still absent after pulling it." "$pull_log"
  log_timing "pull $model" "$started"
}

# Make the Vision model available before the backend starts, because the backend looks for it when it
# resumes unfinished documents. Never fails startup: Vision is optional, and documents stay resumable.
prepare_vision_model() {
  local started
  case "$AI_TUTOR_VISION" in
    on|1|true|yes) ;;
    auto)
      if [[ -z "$(nvidia-smi -L 2>/dev/null)" ]]; then
        log "Vision: no GPU found, so PDF figures use OCR only"
        return 0
      fi
      ;;
    *)
      log "Vision: off (AI_TUTOR_VISION=$AI_TUTOR_VISION), so PDF figures use OCR only"
      return 0
      ;;
  esac
  if ollama_has_model "$AI_TUTOR_VISION_MODEL"; then
    log "Vision: model already exists: $AI_TUTOR_VISION_MODEL"
    return 0
  fi
  log "Vision: pulling $AI_TUTOR_VISION_MODEL"
  started="$(now)"
  if ollama pull "$AI_TUTOR_VISION_MODEL" >>"$LOG_DIR/ollama-pull-vision.log" 2>&1 && ollama_has_model "$AI_TUTOR_VISION_MODEL"; then
    log_timing "pull $AI_TUTOR_VISION_MODEL" "$started"
  else
    log "WARNING: could not pull $AI_TUTOR_VISION_MODEL (see $LOG_DIR/ollama-pull-vision.log); continuing with OCR only"
  fi
}

# prepare_vision_model runs in the background while the chat and embedding models are pulled (they come
# from Hugging Face and the Ollama registry; the ~3 GB Vision model used to download only after them).
# Its messages go to their own file, so it never holds the notebook's output pipe; finish_vision_pull
# awaits it where it used to run - before the warmup and the backend start - and prints them. Like
# prepare_vision_model itself, it never fails startup.
VISION_PULL_OUTPUT="$RUNTIME_DIR/vision-pull-output.log"
start_vision_pull() {
  ( trap - ERR; prepare_vision_model ) >"$VISION_PULL_OUTPUT" 2>&1 &
  VISION_PULL_PID=$!
}
finish_vision_pull() {
  [[ -n "$VISION_PULL_PID" ]] || return 0
  local started status=0
  started="$(now)"
  wait "$VISION_PULL_PID" || status=$?
  VISION_PULL_PID=""
  cat "$VISION_PULL_OUTPUT" 2>/dev/null || true
  (( status == 0 )) || log "WARNING: Vision model preparation stopped (exit $status); PDF figures use OCR only"
  log_timing "wait for vision pull" "$started"
}

prepare_kaggle_chroma() {
  local chroma_path="$AI_TUTOR_VECTORSTORE_DIR" marker current_model timestamp backup_path
  if [[ -n "${DATABASE_URL:-}" ]]; then
    log "Document vectors are stored in PostgreSQL (pgvector); no local Chroma to prepare"
    return
  fi
  marker="$chroma_path/.embedding_model"

  case "$(realpath -m "$chroma_path")" in
    "$(realpath -m "$MANAGED_STATE_ROOT")"/*) ;;
    *) fail "Refusing to manage Chroma outside $MANAGED_STATE_ROOT: $chroma_path" ;;
  esac
  mkdir -p "$chroma_path"
  if [[ -f "$marker" ]]; then
    current_model="$(tr -d '\r\n' <"$marker")"
    if [[ "$current_model" == "$OLLAMA_EMBEDDING_MODEL" ]]; then
      log "Chroma embedding marker matches: $current_model"
      return
    fi
  elif [[ -n "$(find "$chroma_path" -mindepth 1 -maxdepth 1 -print -quit)" ]]; then
    current_model="<missing marker; existing model unknown>"
  else
    printf '%s\n' "$OLLAMA_EMBEDDING_MODEL" >"$marker"
    log "Initialized Chroma embedding marker: $OLLAMA_EMBEDDING_MODEL"
    return
  fi

  log "WARNING: Embedding model changed or cannot be verified"
  log "old: $current_model"
  log "new: $OLLAMA_EMBEDDING_MODEL"
  [[ "$REBUILD_CHROMA_ON_EMBEDDING_CHANGE" == "1" ]] ||
    fail "Chroma rebuild is disabled. Set REBUILD_CHROMA_ON_EMBEDDING_CHANGE=1 or provide a compatible database."

  timestamp="$(date +%Y%m%d-%H%M%S)"
  backup_path="${chroma_path}.backup-${timestamp}"
  [[ ! -e "$backup_path" ]] || backup_path="${backup_path}-$$"
  mv "$chroma_path" "$backup_path"
  mkdir -p "$chroma_path"
  printf '%s\n' "$OLLAMA_EMBEDDING_MODEL" >"$marker"
  log "Old ChromaDB moved to: $backup_path"

  # SQLite indexed_documents is authoritative. Clear only that derived registry
  # so incremental ingestion repopulates the rebuilt vectorstore. (Never reached with PostgreSQL:
  # this function returns early, so the shared registry is never cleared from here.)
  if [[ -f "$AI_TUTOR_DATABASE_PATH" ]]; then
    python - "$AI_TUTOR_DATABASE_PATH" <<'PY'
import sqlite3, sys
with sqlite3.connect(sys.argv[1]) as connection:
    exists = connection.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='indexed_documents'"
    ).fetchone()
    if exists:
        connection.execute("DELETE FROM indexed_documents")
PY
    log "Cleared SQLite indexed_documents for embedding-model reindex"
  fi
}

# Ollama's own breakdown of one warmup response (nanoseconds in the JSON): load vs prompt vs generation,
# so a slow warmup in the log can be attributed to the model load itself or to inference.
log_ollama_durations() {
  python - "$1" "$2" <<'PY' || true
import json, sys
label, path = sys.argv[1], sys.argv[2]
data = json.load(open(path))
parts = [f"{key}={data[key] / 1e9:.1f}s" for key in ("load_duration", "prompt_eval_duration", "eval_duration", "total_duration") if key in data]
parts += [f"{key}={data[key]}" for key in ("prompt_eval_count", "eval_count") if key in data]
print(f"[ai-tutor] Ollama {label} warmup: {' '.join(parts)}")
PY
}

# Warmup diagnostics: log only, they never fail startup and change no model setting. On a Colab T4 the
# Qwen warmup takes minutes although its 4.7 GB of weights end up 100% on the GPU, so the log records
# what the host did meanwhile: CPUs, memory, the Ollama and driver versions and the CUDA library Ollama
# picked; the CUDA JIT cache size before and after (growth means GPU kernels were compiled during the
# load); 5-second vmstat and GPU samples during the warmup (CPU-bound, disk-bound or memory pressure);
# Ollama's own load lines. Opt-in with AI_TUTOR_WARMUP_REPEAT_PROBE=1 (off in normal startup, because it
# adds a request to the critical path): one repeat of the identical chat request once Qwen is loaded
# (same model, num_ctx and keep_alive, so no reload); if the repeat is fast, the warmup cost was one-time.
AI_TUTOR_WARMUP_REPEAT_PROBE="${AI_TUTOR_WARMUP_REPEAT_PROBE:-0}"
CUDA_JIT_CACHE_DIR="${CUDA_CACHE_PATH:-$HOME/.nv/ComputeCache}"
WARMUP_VMSTAT_LOG="$LOG_DIR/warmup-vmstat.log"
WARMUP_GPU_LOG="$LOG_DIR/warmup-gpu.log"
JIT_CACHE_MB_BEFORE=""

jit_cache_mb() { du -sm "$CUDA_JIT_CACHE_DIR" 2>/dev/null | awk '{print $1}' || true; }

start_warmup_diagnostics() {
  log "Warmup host: cpus=$(nproc 2>/dev/null || echo unknown) $(ollama -v 2>/dev/null | tail -n 1 || true)"
  free -m 2>/dev/null | sed 's/^/[ai-tutor] memory: /' || true
  nvidia-smi --query-gpu=name,driver_version,pstate,clocks.sm,clocks.max.sm,temperature.gpu --format=csv,noheader 2>/dev/null |
    sed 's/^/[ai-tutor] gpu: /' || true
  grep -E 'inference compute' "$LOG_DIR/ollama.log" 2>/dev/null | tail -n 2 | sed 's/^/[ai-tutor] ollama: /' || true
  JIT_CACHE_MB_BEFORE="$(jit_cache_mb)"
  log "CUDA JIT cache before warmup: ${JIT_CACHE_MB_BEFORE:-0} MB ($CUDA_JIT_CACHE_DIR)"
  if command -v vmstat >/dev/null 2>&1; then
    vmstat -n 5 >"$WARMUP_VMSTAT_LOG" 2>&1 &
    WARMUP_SAMPLER_PIDS+=" $!"
  fi
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,pstate,clocks.sm --format=csv,noheader -l 5 \
      >"$WARMUP_GPU_LOG" 2>&1 &
    WARMUP_SAMPLER_PIDS+=" $!"
  fi
}

summarize_warmup_samples() {
  # vmstat: the first sample averages since boot and is skipped; free is in KB, bi in 1 KB blocks/s.
  [[ -s "$WARMUP_VMSTAT_LOG" ]] && awk '
    $0 ~ /us +sy +id/ { for (i = 1; i <= NF; i++) col[$i] = i; next }
    !("us" in col) || $1 !~ /^[0-9]+$/ { next }
    ++row == 1 { next }
    { n++; us += $col["us"]; sy += $col["sy"]; id += $col["id"]; wa += $col["wa"]; run += $col["r"]
      if ($col["bi"] > bi) bi = $col["bi"]
      if (minfree == "" || $col["free"] < minfree) minfree = $col["free"]
      swap += $col["si"] + $col["so"] }
    END { if (n) printf "[ai-tutor] Host during warmup (%d samples, 5s): cpu user=%.0f%% system=%.0f%% idle=%.0f%% iowait=%.0f%% runnable=%.1f max disk read=%d KB/s min free=%d MB swap in+out=%d\n", n, us / n, sy / n, id / n, wa / n, run / n, bi, minfree / 1024, swap }
  ' "$WARMUP_VMSTAT_LOG" || true
  [[ -s "$WARMUP_GPU_LOG" ]] && awk -F', *' '
    NF >= 5 && $2 ~ /MiB/ { n++; m = $2 + 0; u = $3 + 0; c = $5 + 0
      if (n == 1) first = m
      last = m; if (m > maxm) maxm = m; util += u; if (u > maxu) maxu = u
      if (minc == "" || c < minc) minc = c; if (c > maxc) maxc = c }
    END { if (n) printf "[ai-tutor] GPU during warmup (%d samples, 5s): memory %d -> %d MiB (max %d), utilization avg %.0f%% max %d%%, SM clock %d-%d MHz\n", n, first, last, maxm, util / n, maxu, minc, maxc }
  ' "$WARMUP_GPU_LOG" || true
}

finish_warmup_diagnostics() {
  local after
  stop_warmup_samplers
  after="$(jit_cache_mb)"
  log "CUDA JIT cache after warmup: ${after:-0} MB (before: ${JIT_CACHE_MB_BEFORE:-0} MB; growth means GPU kernels were compiled during the load)"
  summarize_warmup_samples
  log "Ollama load lines (full log: $LOG_DIR/ollama.log; samples: $WARMUP_VMSTAT_LOG, $WARMUP_GPU_LOG):"
  grep -E 'runner started in|offloaded [0-9]+/[0-9]+ layers|"model weights"|"kv cache"|"compute graph"|"total memory"' \
    "$LOG_DIR/ollama.log" 2>/dev/null | tail -n 12 | sed 's/^/[ai-tutor] ollama: /' || true
  free -m 2>/dev/null | sed 's/^/[ai-tutor] memory: /' || true
}

repeat_warm_chat_request() {
  case "${AI_TUTOR_WARMUP_REPEAT_PROBE,,}" in 1|true|yes|on) ;; *) return 0 ;; esac
  [[ -n "$CHAT_WARMUP_REQUEST" ]] || return 0
  local started
  started="$(now)"
  if curl --fail --silent --show-error --max-time 120 -o "$RUNTIME_DIR/warmup-chat-repeat.json" \
      -H 'Content-Type: application/json' "$OLLAMA_HOST/api/generate" -d "$CHAT_WARMUP_REQUEST"; then
    log_timing "repeat chat request (warm)" "$started"
    log_ollama_durations "chat repeat" "$RUNTIME_DIR/warmup-chat-repeat.json"
  else
    log "WARNING: the warm repeat of the chat request failed (diagnostic only); startup continues"
  fi
}

CHAT_WARMUP_REQUEST=""
CHAT_WARMUP_LOG="$LOG_DIR/warmup-chat.log"
CHAT_WARMUP_RESPONSE="$RUNTIME_DIR/warmup-chat.json"
MODELS_WARMED_MARKER=""
WARMUP_STARTED=""

# Phase 1 of the once-per-runtime warmup. Only the startup default (Qwen) and the embedding model are
# warmed: Gemma is lazy (see /api/models/{id}/prepare) and is never pulled or warmed at startup.
# The embedding request is sent first and awaited here (indexing needs it); the chat request runs in the
# background meanwhile, so its load overlaps the embedding warmup, the Chroma check, indexing and the
# FastAPI/frontend/nginx startup. finish_model_warmup awaits it before startup reports success, so the
# first Chat/Quiz request still finds Qwen loaded with the Chat num_ctx and keep_alive. Both models fit
# in VRAM together (see the residency note above); if Ollama serializes the two loads, nothing is lost.
start_model_warmup() {
  local key started embedding_request chat_request
  key="$(printf '%s\n%s\n%s\n%s\n' "$OLLAMA_CHAT_MODEL" "$OLLAMA_EMBEDDING_MODEL" "$AI_TUTOR_CHAT_NUM_CTX" \
    "$AI_TUTOR_GENERATION_KEEP_ALIVE" | sha256sum | awk '{print $1}')"
  MODELS_WARMED_MARKER="$RUNTIME_DIR/models-warmed-$key"
  if [[ -f "$MODELS_WARMED_MARKER" ]]; then
    log "Model warmup already completed in this runtime"
    MODELS_WARMED_MARKER=""
    return
  fi
  start_warmup_diagnostics
  WARMUP_STARTED="$(now)"
  embedding_request="$(python -c 'import json, os; print(json.dumps({"model": os.environ["OLLAMA_EMBEDDING_MODEL"], "input": "AI Tutor embedding health check.", "keep_alive": os.environ["AI_TUTOR_GENERATION_KEEP_ALIVE"]}))')"
  log "Warming embedding model"
  started="$(now)"
  # Sent before the chat request so that, if Ollama loads one model at a time, the embedding model
  # (needed by indexing) goes first and the app startup overlaps the longer Qwen load.
  curl --fail --silent --show-error --max-time 180 -o "$RUNTIME_DIR/warmup-embedding.json" \
    -H 'Content-Type: application/json' "$OLLAMA_HOST/api/embed" -d "$embedding_request" &
  local embedding_pid=$!
  if [[ "$LLM_BACKEND" == "vllm" ]]; then
    log "Chat model is served by vLLM (loaded at its startup); skipping the Ollama chat warmup"
  else
    chat_request="$(python -c 'import json, os; print(json.dumps({"model": os.environ["OLLAMA_CHAT_MODEL"], "prompt": "Reply with OK.", "stream": False, "keep_alive": os.environ["AI_TUTOR_GENERATION_KEEP_ALIVE"], "options": {"num_ctx": int(os.environ["AI_TUTOR_CHAT_NUM_CTX"])}}))')"
    CHAT_WARMUP_REQUEST="$chat_request"
    log "Warming chat model in the background (num_ctx=$AI_TUTOR_CHAT_NUM_CTX keep_alive=$AI_TUTOR_GENERATION_KEEP_ALIVE; log: $CHAT_WARMUP_LOG)"
    # Own log, not the notebook's pipe; no ERR trap inside (its status is checked by finish_model_warmup).
    (
      trap - ERR
      chat_started="$(now)"
      curl --fail --silent --show-error --max-time 600 -o "$CHAT_WARMUP_RESPONSE" \
        -H 'Content-Type: application/json' "$OLLAMA_HOST/api/generate" -d "$chat_request"
      log_timing "warmup chat model" "$chat_started"
    ) >"$CHAT_WARMUP_LOG" 2>&1 &
    CHAT_WARMUP_PID=$!
  fi
  local embedding_status=0
  wait "$embedding_pid" || embedding_status=$?
  (( embedding_status == 0 )) || fail "Embedding model warmup failed (exit $embedding_status): $OLLAMA_EMBEDDING_MODEL" "$LOG_DIR/ollama.log"
  python -c 'import json, sys; data=json.load(open(sys.argv[1])); assert data.get("embeddings"), "Embedding warmup returned no vector"' \
    "$RUNTIME_DIR/warmup-embedding.json"
  log_timing "warmup embedding model" "$started"
  log_ollama_durations embedding "$RUNTIME_DIR/warmup-embedding.json"
}

# Phase 2: awaits the background chat warmup (a failure stops startup like before), then records the
# residency evidence and the once-per-runtime marker.
finish_model_warmup() {
  [[ -n "$MODELS_WARMED_MARKER" ]] || return 0
  local started status=0
  started="$(now)"
  if [[ -n "$CHAT_WARMUP_PID" ]]; then
    wait "$CHAT_WARMUP_PID" || status=$?
    CHAT_WARMUP_PID=""
    cat "$CHAT_WARMUP_LOG"
    (( status == 0 )) || fail "Chat model warmup failed (exit $status): $OLLAMA_CHAT_MODEL" "$CHAT_WARMUP_LOG"
    log_ollama_durations chat "$CHAT_WARMUP_RESPONSE"
  fi
  log_timing "wait for chat warmup" "$started"
  log_timing "model warmup (total)" "$WARMUP_STARTED"
  finish_warmup_diagnostics
  repeat_warm_chat_request
  # Evidence for the log: the chat model (Ollama backend) and the embedding model stay resident;
  # `ollama ps` shows their size, CONTEXT and GPU/CPU split, and nvidia-smi the VRAM actually used.
  log "Models resident after warmup (expected: $OLLAMA_CHAT_MODEL with context $AI_TUTOR_CHAT_NUM_CTX, and $OLLAMA_EMBEDDING_MODEL):"
  ollama ps || true
  nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv || true
  touch "$MODELS_WARMED_MARKER"
}

assert_health_models() {
  local url="$1" payload
  payload="$(curl --fail --silent --show-error --max-time 5 "$url")"
  printf '%s\n' "$payload"
  HEALTH_PAYLOAD="$payload" python -c 'import json, os, sys; data=json.loads(os.environ["HEALTH_PAYLOAD"]); expected=(os.environ["OLLAMA_CHAT_MODEL"], os.environ["OLLAMA_EMBEDDING_MODEL"]); actual=(data.get("chat_model"), data.get("embedding_model")); sys.exit(0 if data.get("status") == "ok" and actual == expected else f"Health model mismatch or degraded: expected={expected}, actual={actual}, response={data}")'
}

for service in nginx frontend backend vllm ollama; do stop_pid "$service"; done
nginx -s stop -c "$NGINX_CONF" 2>/dev/null || true

log "Starting Ollama"
stage_started="$(now)"
ollama serve >"$LOG_DIR/ollama.log" 2>&1 & echo $! >"$RUNTIME_DIR/ollama.pid"
wait_http "Ollama" "$OLLAMA_HOST/api/tags" 120 "$LOG_DIR/ollama.log"
log_timing "ollama serve ready" "$stage_started"

models_started="$(now)"
start_vision_pull
if [[ "$LLM_BACKEND" != "vllm" && "$OLLAMA_CHAT_MODEL" == hf.co/* ]] && ! ollama_has_model "$OLLAMA_CHAT_MODEL" &&
   ! ollama_has_model "$OLLAMA_EMBEDDING_MODEL"; then
  # Both required models are missing: pull them concurrently, each into its own log. Both pulls are
  # always awaited (no orphan keeps the notebook's output pipe open) and startup stops if either fails.
  log "Pulling Hugging Face chat model $OLLAMA_CHAT_MODEL and embedding model $OLLAMA_EMBEDDING_MODEL in parallel"
  pull_model "$OLLAMA_CHAT_MODEL" "$LOG_DIR/ollama-pull-chat.log" & chat_pull_pid=$!
  pull_model "$OLLAMA_EMBEDDING_MODEL" "$LOG_DIR/ollama-pull-embedding.log" & embedding_pull_pid=$!
  chat_pull_status=0; wait "$chat_pull_pid" || chat_pull_status=$?
  embedding_pull_status=0; wait "$embedding_pull_pid" || embedding_pull_status=$?
  (( chat_pull_status == 0 )) || fail "Chat model pull failed (exit $chat_pull_status): $OLLAMA_CHAT_MODEL" "$LOG_DIR/ollama-pull-chat.log"
  (( embedding_pull_status == 0 )) || fail "Embedding model pull failed (exit $embedding_pull_status): $OLLAMA_EMBEDDING_MODEL" "$LOG_DIR/ollama-pull-embedding.log"
elif [[ "$LLM_BACKEND" == "vllm" ]]; then
  # Started before the embedding model is warmed so vLLM can reserve its GPU memory share first.
  log "LLM_BACKEND=vllm: starting vLLM instead of pulling $OLLAMA_CHAT_MODEL into Ollama"
  VLLM_PORT="$VLLM_PORT" bash "$PROJECT_ROOT/deployment/start_vllm.sh"
elif [[ "$OLLAMA_CHAT_MODEL" == hf.co/* ]] && ! ollama_has_model "$OLLAMA_CHAT_MODEL"; then
  log "Pulling Hugging Face chat model $OLLAMA_CHAT_MODEL"
  pull_model "$OLLAMA_CHAT_MODEL"
elif [[ "$RECREATE_OLLAMA_MODEL" == "1" ]] || ! ollama_has_model "$OLLAMA_CHAT_MODEL"; then
  [[ -n "$GGUF_MODEL_PATH" ]] || fail "GGUF_MODEL_PATH must be set because chat model '$OLLAMA_CHAT_MODEL' is absent."
  [[ -f "$GGUF_MODEL_PATH" ]] || fail "GGUF file does not exist: $GGUF_MODEL_PATH"
  MODELFILE="$RUNTIME_DIR/Modelfile"
  printf 'FROM "%s"\n\nPARAMETER temperature 0.1\nPARAMETER num_ctx 4096\n' "$GGUF_MODEL_PATH" >"$MODELFILE"
  log "Creating Ollama model $OLLAMA_CHAT_MODEL from the configured GGUF"
  ollama create "$OLLAMA_CHAT_MODEL" -f "$MODELFILE" >>"$LOG_DIR/ollama.log" 2>&1
fi

# Gemma is lazy: only Qwen (above) is pulled at startup. Every other configured
# model is pulled on demand the first time a user actually selects and uses it (see
# backend.model_registry.prepare_generation_model, reached through /api/models/{id}/prepare).
if [[ "$LLM_BACKEND" == "vllm" ]]; then
  log "LLM_BACKEND=vllm: no optional Ollama generation models are preloaded."
elif [[ "$PRELOAD_ALL_MODELS" == "true" || "$PRELOAD_ALL_MODELS" == "1" ]]; then
  IFS=',' read -r -a generation_models <<< "$AVAILABLE_MODELS"
  for generation_model in "${generation_models[@]}"; do
    generation_model="${generation_model//[[:space:]]/}"
    [[ -z "$generation_model" || "$generation_model" == "$OLLAMA_CHAT_MODEL" ]] && continue
    if ollama_has_model "$generation_model"; then log "Generation model already exists: $generation_model"
    else log "Preloading optional generation model $generation_model"; pull_model "$generation_model"
    fi
  done
else
  log "Optional generation models are lazy; set PRELOAD_ALL_MODELS=true only for benchmarking."
fi

if ! ollama_has_model "$OLLAMA_EMBEDDING_MODEL"; then
  log "Pulling embedding model $OLLAMA_EMBEDDING_MODEL"
  pull_model "$OLLAMA_EMBEDDING_MODEL"
else
  log "Embedding model already exists: $OLLAMA_EMBEDDING_MODEL"
fi
finish_vision_pull
log_timing "model pulls (total)" "$models_started"

start_model_warmup

stage_started="$(now)"
prepare_kaggle_chroma
log_timing "chroma check" "$stage_started"

if [[ "${AI_TUTOR_AUTO_INDEX_DATA:-1}" == "1" ]]; then
  log "Incrementally indexing PDF/TXT files in $AI_TUTOR_DATA_DIR"
  stage_started="$(now)"
  cd "$PROJECT_ROOT"
  python -m backend.ingest >>"$LOG_DIR/backend.log" 2>&1
  log_timing "indexing" "$stage_started"
fi

log "Starting FastAPI"
stage_started="$(now)"
cd "$PROJECT_ROOT"
python -m uvicorn backend.main:app --host 127.0.0.1 --port "$BACKEND_PORT" >>"$LOG_DIR/backend.log" 2>&1 &
echo $! >"$RUNTIME_DIR/backend.pid"
wait_http "FastAPI" "http://127.0.0.1:$BACKEND_PORT/api/health" 120 "$LOG_DIR/backend.log"
log "Backend health:"
assert_health_models "http://127.0.0.1:$BACKEND_PORT/api/health"
log_timing "fastapi ready" "$stage_started"

log "Starting frontend"
stage_started="$(now)"
cd "$PROJECT_ROOT/frontend"
API_BASE_URL="" FRONTEND_HOST=127.0.0.1 node server.js >"$LOG_DIR/frontend.log" 2>&1 &
echo $! >"$RUNTIME_DIR/frontend.pid"
wait_http "Frontend" "http://127.0.0.1:$FRONTEND_PORT/" 60 "$LOG_DIR/frontend.log"
log_timing "frontend ready" "$stage_started"

log "Starting Nginx"
stage_started="$(now)"
# A new id per start, sent by nginx on every /api/ response as X-AI-Tutor-Instance (nginx.kaggle.conf
# includes this file). The notebook compares it through the permanent Cloudflare gateway: an older
# deployment that is still healthy answers /api/health with the same payload, never with this id.
AI_TUTOR_INSTANCE_ID="$(python -c 'import secrets; print(secrets.token_hex(8))')"
printf 'add_header X-AI-Tutor-Instance "%s" always;\n' "$AI_TUTOR_INSTANCE_ID" >"$RUNTIME_DIR/nginx-instance.conf"
rm -f "$RUNTIME_DIR/instance-id"
nginx -c "$NGINX_CONF" >"$LOG_DIR/nginx.log" 2>&1
# The config names its own pid file; keep a copy where stop_pid looks when the two differ.
nginx_pid_file="$(awk '$1 == "pid" { sub(/;$/, "", $2); print $2; exit }' "$NGINX_CONF")"
if [[ -n "$nginx_pid_file" && "$nginx_pid_file" != "$RUNTIME_DIR/nginx.pid" ]]; then
  cp "$nginx_pid_file" "$RUNTIME_DIR/nginx.pid" 2>/dev/null || true
fi
wait_http "Public gateway" "http://127.0.0.1:$PUBLIC_PORT/" 30 "$LOG_DIR/nginx.log"
wait_http "Proxied health endpoint" "http://127.0.0.1:$PUBLIC_PORT/api/health" 30 "$LOG_DIR/nginx.log"
log "Proxied health:"
assert_health_models "http://127.0.0.1:$PUBLIC_PORT/api/health"
# Published for the notebook only once nginx really sends it (a config without the include would not);
# without the file the notebook keeps its payload-only gateway check.
proxied_headers="$(curl --fail --silent --max-time 5 -D - -o /dev/null "http://127.0.0.1:$PUBLIC_PORT/api/health" || true)"
if [[ "${proxied_headers,,}" == *"x-ai-tutor-instance: ${AI_TUTOR_INSTANCE_ID}"* ]]; then
  printf '%s\n' "$AI_TUTOR_INSTANCE_ID" >"$RUNTIME_DIR/instance-id"
  log "Instance id is sent by nginx (X-AI-Tutor-Instance)"
else
  log "WARNING: nginx does not send X-AI-Tutor-Instance; the gateway check can only compare the health payload"
fi
log_timing "nginx ready" "$stage_started"

# Startup is only reported successful once the background Qwen warmup has finished.
finish_model_warmup

log "All services are running"
for service in ollama vllm backend frontend nginx; do
  pid="$(cat "$RUNTIME_DIR/$service.pid" 2>/dev/null || true)"
  printf '%-10s PID=%s status=%s\n' "$service" "${pid:-unknown}" "$([[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null && echo running || echo unknown)"
done
ollama list
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader 2>/dev/null || log "GPU is not available"
