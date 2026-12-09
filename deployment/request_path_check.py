"""Measure the full request path: browser-facing URL -> Cloudflare -> cloudflared -> nginx -> FastAPI.

  health  GET /api/health through every hop that is configured (backend, nginx, tunnel, Worker) and
          report status + latency.
  quiz    Log in as a TEST account and run one real POST /api/quiz/generate through a chosen base URL,
          timing it end to end. This is the longest synchronous request in the app (its server-side
          budget is QUIZ_TOTAL_DEADLINE_S = 570 s, nginx allows 600 s), so it shows whether a proxy in
          front of nginx cuts it: HTTP 524 = Cloudflare's ~100 s origin response timeout, 504 = nginx.
          It creates one quiz for that account; use a dedicated test account and document.

Every result is appended to <benchmark-dir>/request_path.csv for the Chapter 5 measurements. The
password is read from AI_TUTOR_TEST_PASSWORD and never printed.

  python deployment/request_path_check.py health [--gateway URL] [--tunnel URL]
  AI_TUTOR_TEST_EMAIL=... AI_TUTOR_TEST_PASSWORD=... \
  python deployment/request_path_check.py quiz --base-url https://<worker-or-named-host> --document-id <id>
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

AUTH_COOKIE_NAME = os.environ.get("AI_TUTOR_AUTH_COOKIE_NAME", "ai_tutor_session")
USER_AGENT = "ai-tutor-request-path-check"
CSV_FIELDS = ("timestamp_utc", "check", "hop", "url", "http_status", "elapsed_s", "outcome", "detail", "pod_id", "gpu")


def classify(status: int | None, error: str = "") -> str:
    if status == 200:
        return "ok"
    if status == 524:
        return "cloudflare-timeout-524"
    if status == 504:
        return "nginx-gateway-timeout-504"
    if status == 502:
        return "bad-gateway-502"
    if status is None:
        return f"no-response ({error})" if error else "no-response"
    return f"http-{status}"


def request(url: str, method: str = "GET", body: dict | None = None, cookie: str = "", timeout: float = 30,
            opener: Callable = urllib.request.urlopen) -> tuple[int | None, dict, str, float]:
    """(status, json payload or {}, Set-Cookie value for the session or "", elapsed seconds)."""
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    if cookie:
        headers["Cookie"] = cookie
    started = time.time()
    try:
        with opener(urllib.request.Request(url, data=data, method=method, headers=headers), timeout=timeout) as response:
            status, raw, set_cookies = response.status, response.read(), response.headers.get_all("Set-Cookie") or []
    except urllib.error.HTTPError as error:
        status, raw, set_cookies = error.code, error.read(), []
    except Exception as error:  # timeout, DNS, connection reset
        return None, {"error": f"{type(error).__name__}: {error}"}, "", time.time() - started
    elapsed = time.time() - started
    try:
        payload = json.loads(raw or b"{}")
    except ValueError:
        payload = {"raw": raw[:300].decode(errors="ignore")}
    session = ""
    for header in set_cookies:
        first = header.split(";", 1)[0].strip()
        if first.startswith(AUTH_COOKIE_NAME + "="):
            session = first
    return status, payload if isinstance(payload, dict) else {"value": payload}, session, elapsed


def gpu_name() -> str:
    try:
        import subprocess
        result = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                                capture_output=True, text=True, timeout=10)
        return result.stdout.strip().splitlines()[0] if result.returncode == 0 and result.stdout.strip() else ""
    except Exception:
        return ""


def append_rows(benchmark_dir: Path, rows: list[dict]) -> Path:
    benchmark_dir.mkdir(parents=True, exist_ok=True)
    path = benchmark_dir / "request_path.csv"
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        if new:
            writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in CSV_FIELDS})
    return path


def _row(check: str, hop: str, url: str, status, elapsed: float, outcome: str, detail: str = "") -> dict:
    return {"timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "check": check, "hop": hop,
            "url": url, "http_status": status if status is not None else "", "elapsed_s": f"{elapsed:.2f}",
            "outcome": outcome, "detail": detail[:300], "pod_id": os.environ.get("RUNPOD_POD_ID", ""), "gpu": gpu_name()}


def hops(args) -> list[tuple[str, str]]:
    result = [("backend", f"http://127.0.0.1:{args.backend_port}"), ("nginx", f"http://127.0.0.1:{args.public_port}")]
    tunnel = args.tunnel
    if not tunnel and args.runtime_dir and (Path(args.runtime_dir) / "cloudflared.url").exists():
        tunnel = (Path(args.runtime_dir) / "cloudflared.url").read_text().strip()
    if tunnel:
        result.append(("tunnel", tunnel.rstrip("/")))
    gateway = args.gateway or os.environ.get("AI_TUTOR_GATEWAY_URL", "")
    if gateway:
        result.append(("worker", gateway.rstrip("/")))
    return result


def check_health(args) -> int:
    rows, failures = [], 0
    for hop, base in hops(args):
        status, payload, _, elapsed = request(f"{base}/api/health", timeout=20)
        outcome = classify(status, payload.get("error", ""))
        if status == 200 and payload.get("status") != "ok":
            outcome = f"degraded ({payload.get('status')})"
        failures += outcome != "ok"
        print(f"{hop:<8} {outcome:<28} {elapsed:6.2f}s  {base}")
        rows.append(_row("health", hop, base, status, elapsed, outcome,
                         json.dumps({k: payload.get(k) for k in ("status", "chat_model", "embedding_model", "missing_models")})))
    print("results appended to", append_rows(Path(args.benchmark_dir), rows))
    return 1 if failures else 0


def check_quiz(args) -> int:
    email = os.environ.get("AI_TUTOR_TEST_EMAIL", "").strip()
    password = os.environ.get("AI_TUTOR_TEST_PASSWORD", "")
    if not (email and password):
        print("Set AI_TUTOR_TEST_EMAIL and AI_TUTOR_TEST_PASSWORD (a dedicated test account).")
        return 2
    base = args.base_url.rstrip("/")
    status, payload, cookie, elapsed = request(f"{base}/api/auth/login", "POST", {"email": email, "password": password})
    if status != 200 or not cookie:
        print(f"login failed: {classify(status, payload.get('error', ''))} {payload.get('detail', '')}")
        return 1
    body = {"document_id": args.document_id, "assessment_scope": "document", "difficulty": args.difficulty,
            "quiz_name": f"request-path-check {datetime.now(timezone.utc):%Y-%m-%d %H:%M}", "regenerate": True}
    if args.question_count:
        body["question_count"] = args.question_count
    print(f"POST {base}/api/quiz/generate (this can take several minutes)...", flush=True)
    status, payload, _, elapsed = request(f"{base}/api/quiz/generate", "POST", body, cookie=cookie, timeout=args.timeout)
    outcome = classify(status, payload.get("error", ""))
    if status == 200:
        detail = f"quiz_id={payload.get('quiz_id')} questions={payload.get('question_count')} status={payload.get('status', '')}"
    else:
        detail = str(payload.get("detail") or payload.get("error") or payload)[:300]
    print(f"quiz generation: {outcome} after {elapsed:.1f}s ({detail})")
    if outcome == "cloudflare-timeout-524":
        print("Cloudflare closed the request after ~100 s without a response. The backend may still finish "
              "and save the quiz; it will then appear in the Quiz library. See RUNPOD_DEPLOYMENT.md (long requests).")
    print("results appended to", append_rows(Path(args.benchmark_dir), [_row("quiz", "public", base, status, elapsed, outcome, detail)]))
    return 0 if outcome == "ok" else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="AI Tutor request-path check")
    parser.add_argument("--benchmark-dir", default=os.environ.get("AI_TUTOR_BENCHMARK_DIR", "benchmarks"))
    sub = parser.add_subparsers(dest="command", required=True)
    health = sub.add_parser("health")
    health.add_argument("--backend-port", default=os.environ.get("BACKEND_PORT", "8000"))
    health.add_argument("--public-port", default=os.environ.get("PUBLIC_PORT", "7860"))
    health.add_argument("--runtime-dir", default=os.environ.get("AI_TUTOR_RUNTIME_DIR", ""))
    health.add_argument("--tunnel", default="")
    health.add_argument("--gateway", default="")
    quiz = sub.add_parser("quiz")
    quiz.add_argument("--base-url", required=True)
    quiz.add_argument("--document-id", required=True)
    quiz.add_argument("--difficulty", choices=("easy", "medium", "difficult"), default="medium")
    quiz.add_argument("--question-count", type=int, default=0)
    quiz.add_argument("--timeout", type=float, default=700)
    args = parser.parse_args(argv)
    return check_health(args) if args.command == "health" else check_quiz(args)


if __name__ == "__main__":
    sys.exit(main())
