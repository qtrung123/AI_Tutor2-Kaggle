#!/usr/bin/env bash
# One-shot health report for AI Tutor in a RunPod Pod. Exit 0 only when every required check passes.
#   - every hop of the request path answers /api/health (backend, nginx, tunnel, Worker URL)
#   - Ollama, FastAPI, Node and nginx listen on loopback only (nothing internal is published)
#   - the state on the volume passes SQLite quick_check; latest backup age; disk space; GPU and models
#
#   healthcheck.sh [--quick]     --quick skips the public URLs and the state check
set -Euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=deployment/runpod/env.sh
source "$SCRIPT_DIR/env.sh"
quick=0
[[ "${1:-}" == "--quick" ]] && quick=1

failures=0
pass() { printf '  [ok]   %s\n' "$*"; }
warn() { printf '  [warn] %s\n' "$*"; }
fail() { printf '  [FAIL] %s\n' "$*"; failures=$((failures + 1)); }

echo "== Readiness"
if [[ -f "$AI_TUTOR_RUNTIME_DIR/ready.json" ]]; then pass "startup completed: $(tr -d '\n ' <"$AI_TUTOR_RUNTIME_DIR/ready.json")"
elif [[ -f "$AI_TUTOR_RUNTIME_DIR/maintenance" ]]; then warn "services were stopped with stop.sh"
else warn "startup has not completed (see $AI_TUTOR_LOG_DIR/start.log)"; fi

echo "== Request path (/api/health)"
if (( quick )); then
  for hop in "backend http://127.0.0.1:$BACKEND_PORT" "nginx http://127.0.0.1:$PUBLIC_PORT"; do
    set -- $hop
    if curl -fsS --max-time 10 "$2/api/health" >/dev/null 2>&1; then pass "$1 $2"; else fail "$1 $2"; fi
  done
else
  python "$AI_TUTOR_APP_DIR/deployment/request_path_check.py" --benchmark-dir "$AI_TUTOR_BENCHMARK_DIR" health \
    --runtime-dir "$AI_TUTOR_RUNTIME_DIR" && pass "all configured hops healthy" || fail "a hop of the request path is unhealthy (lines above)"
fi

echo "== Listeners (must be loopback only)"
if command -v ss >/dev/null 2>&1; then
  for port in 11434 "$BACKEND_PORT" "$FRONTEND_PORT" "$PUBLIC_PORT" 8001; do
    addresses="$(ss -ltnH "sport = :$port" 2>/dev/null | awk '{print $4}' | sed 's/:[0-9]*$//' | sort -u | tr '\n' ' ')"
    if [[ -z "${addresses// /}" ]]; then
      [[ "$port" == 8001 ]] && continue
      fail "nothing listens on :$port"
    elif grep -qvE '^(127\.0\.0\.1|\[::1\]|::1)$' <<<"$(tr ' ' '\n' <<<"$addresses" | sed '/^$/d')"; then
      fail ":$port listens beyond loopback ($addresses)"
    else
      pass ":$port on $addresses"
    fi
  done
else
  warn "ss is not installed; listener check skipped"
fi

echo "== GPU and models"
if nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>/dev/null | sed 's/^/  /'; then :; else warn "nvidia-smi unavailable"; fi
ollama ps 2>/dev/null | sed 's/^/  /' || warn "ollama ps failed"

echo "== State on the volume"
if (( ! quick )) && [[ -f "$AI_TUTOR_DATABASE_PATH" ]]; then
  python "$AI_TUTOR_APP_DIR/deployment/runpod_state.py" verify --state-dir "$AI_TUTOR_STATE_DIR" >/dev/null 2>&1 \
    && pass "SQLite/Chroma quick_check ok ($AI_TUTOR_STATE_DIR)" || fail "state verification failed: python deployment/runpod_state.py verify --state-dir $AI_TUTOR_STATE_DIR"
fi
latest="$(ls -1t "$AI_TUTOR_BACKUP_DIR"/ai-tutor-state-*.tar.gz 2>/dev/null | head -n 1)"
if [[ -n "$latest" ]]; then
  age_min=$(( ( $(date +%s) - $(stat -c %Y "$latest") ) / 60 ))
  (( age_min <= AI_TUTOR_BACKUP_INTERVAL_MINUTES * 2 )) && pass "latest backup ${age_min} min old: $(basename "$latest")" \
    || warn "latest backup is ${age_min} min old: $(basename "$latest")"
else
  warn "no backup yet in $AI_TUTOR_BACKUP_DIR"
fi
df -h "$AI_TUTOR_HOME" 2>/dev/null | awk 'NR == 2 {print "  volume: " $3 " used, " $4 " free (" $5 ")"}'
free_kb="$(df -Pk "$AI_TUTOR_HOME" 2>/dev/null | awk 'NR == 2 {print $4}')"
if [[ -n "$free_kb" ]] && (( free_kb < 5 * 1024 * 1024 )); then fail "less than 5 GB free on the volume"; fi

echo
if (( failures )); then echo "HEALTH: $failures check(s) failed"; exit 1; fi
echo "HEALTH: ok"
