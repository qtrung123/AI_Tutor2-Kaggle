"""Public entry point for a RunPod (or any non-Kaggle) host: Cloudflare tunnel + the permanent Worker.

The Kaggle notebook does the same in its own cells with Kaggle Secrets; this is the environment-variable
version used by deployment/runpod/start.sh. It never prints a credential.

Modes (AI_TUTOR_TUNNEL_MODE):
  quick  A Cloudflare Quick Tunnel (random *.trycloudflare.com URL) to nginx, then ORIGIN_URL in Workers KV
         is set to it, so the existing permanent Worker URL (AI_TUTOR_GATEWAY_URL) keeps working.
  named  A Cloudflare Named Tunnel (CLOUDFLARE_TUNNEL_TOKEN, remotely managed; its public hostname is
         configured in the Cloudflare dashboard to http://127.0.0.1:<PUBLIC_PORT>). Its stable URL is
         AI_TUTOR_NAMED_TUNNEL_URL. When the KV credentials are present, ORIGIN_URL is pointed at that
         URL too, so the Worker URL and the named hostname both serve the app.
  none   No tunnel.

`run` starts cloudflared detached (it keeps running after this process exits), registers the tunnel,
updates KV (while the models are still loading, like EARLY_GATEWAY_UPDATE on Kaggle), then waits for
the local app and verifies /api/health through the tunnel and the Worker. The outcome is written as
JSON to <runtime-dir>/gateway.json; the exit status is 0 only when the public URL is verified.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Optional

QUICK_TUNNEL_URL = re.compile(r"https://(?!api\.)[a-z0-9-]+\.trycloudflare\.com")
GATEWAY_KV_KEY = "ORIGIN_URL"
KV_ENDPOINT = "https://api.cloudflare.com/client/v4/accounts/{account}/storage/kv/namespaces/{namespace}/values/{key}"
KV_PROPAGATION_SECONDS = 60          # Workers KV is eventually consistent: up to ~60 s after a write.
USER_AGENT = "ai-tutor-launcher"
SECRET_ENV_PREFIXES = ("CLOUDFLARE_", "GOOGLE_", "KAGGLE_", "TUNNEL_TOKEN", "SUPABASE_", "DATABASE_URL",
                       "AI_TUTOR_FRONTEND_URL", "RUNPOD_SECRET_")


def log(message: str) -> None:
    print(f"[cloudflare-gateway] {message}", flush=True)


def find_quick_tunnel_url(text: str) -> str:
    match = QUICK_TUNNEL_URL.search(text)
    return match.group(0) if match else ""


def kv_credentials(env=os.environ) -> Optional[tuple[str, str, str]]:
    values = tuple((env.get(name) or "").strip() for name in
                   ("CLOUDFLARE_API_TOKEN", "CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_KV_NAMESPACE_ID"))
    return values if all(values) else None


def redact(text: str, secrets) -> str:
    for secret in secrets:
        if secret:
            text = text.replace(secret, "***")
    return text


def update_gateway_origin(origin_url: str, credentials, opener: Callable = urllib.request.urlopen) -> bool:
    """PUT origin_url into Workers KV (key ORIGIN_URL). Errors are printed with credentials redacted."""
    token, account_id, namespace_id = credentials
    request = urllib.request.Request(
        KV_ENDPOINT.format(account=account_id, namespace=namespace_id, key=GATEWAY_KV_KEY),
        data=origin_url.encode(), method="PUT",
        headers={"Authorization": f"Bearer {token}", "Content-Type": "text/plain", "User-Agent": USER_AGENT},
    )
    try:
        with opener(request, timeout=20) as response:
            status, body = response.status, response.read().decode(errors="ignore")
    except urllib.error.HTTPError as error:
        status, body = error.code, error.read().decode(errors="ignore")
    except Exception as error:  # network failure; never leak the URL with the account/namespace ids
        log(f"KV update request failed: {redact(f'{type(error).__name__}: {error}', credentials)}")
        return False
    try:
        payload = json.loads(body)
    except ValueError:
        payload = {}
    if not isinstance(payload, dict):
        payload = {}
    if status == 200 and payload.get("success", True):
        return True
    messages = "; ".join(f"{item.get('code')}: {item.get('message')}"
                         for item in payload.get("errors") or [] if isinstance(item, dict))
    log(f"KV update failed: HTTP {status} {redact(messages or body[:300], credentials)}")
    return False


def health_ok(payload: dict, chat_model: str, embedding_model: str) -> bool:
    """The same readiness rule as the notebook: healthy, and serving this deployment's models."""
    return (isinstance(payload, dict) and payload.get("status") == "ok"
            and payload.get("chat_model") == chat_model and payload.get("embedding_model") == embedding_model)


def fetch_health(base_url: str, timeout: float, opener: Callable = urllib.request.urlopen) -> dict:
    request = urllib.request.Request(f"{base_url.rstrip('/')}/api/health", headers={"User-Agent": USER_AGENT})
    with opener(request, timeout=timeout) as response:
        if response.status != 200:
            return {}
        return json.load(response)


def wait_for_health(base_url: str, chat_model: str, embedding_model: str, deadline: float,
                    interval: float = 5.0, opener: Callable = urllib.request.urlopen,
                    sleep: Callable = time.sleep, clock: Callable = time.time) -> bool:
    last_error = None
    while True:
        try:
            if health_ok(fetch_health(base_url, 10, opener), chat_model, embedding_model):
                return True
            last_error = "unexpected /api/health payload"
        except Exception as error:
            last_error = f"{type(error).__name__}: {error}"
        if clock() >= deadline:
            log(f"{base_url} not healthy before the deadline: {last_error}")
            return False
        sleep(interval)


def cloudflared_command(mode: str, cloudflared: str, target: str) -> list[str]:
    """argv for cloudflared. The named-tunnel token is passed through the TUNNEL_TOKEN environment
    variable (cloudflared reads it), never on the command line, where `ps` would show it."""
    if mode == "quick":
        return [cloudflared, "tunnel", "--no-autoupdate", "--url", target]
    if mode == "named":
        return [cloudflared, "tunnel", "--no-autoupdate", "run"]
    raise ValueError(f"no cloudflared command for mode {mode!r}")


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        return state != "Z"
    except (OSError, IndexError):
        return True


def stop_cloudflared(runtime_dir: Path) -> None:
    pid_file = runtime_dir / "cloudflared.pid"
    if not pid_file.exists():
        return
    text = pid_file.read_text().strip()
    if text.isdigit() and _pid_alive(int(text)):
        pid = int(text)
        os.kill(pid, signal.SIGTERM)
        for _ in range(40):
            if not _pid_alive(pid):
                break
            time.sleep(0.25)
        else:
            os.kill(pid, signal.SIGKILL)
        log(f"Stopped cloudflared ({pid})")
    pid_file.unlink(missing_ok=True)


def start_cloudflared(mode: str, cloudflared: str, target: str, runtime_dir: Path, log_path: Path,
                      env=os.environ) -> subprocess.Popen:
    stop_cloudflared(runtime_dir)
    # cloudflared gets none of the app's secrets; in named mode only its own tunnel token.
    child_env = {key: value for key, value in env.items() if not key.startswith(SECRET_ENV_PREFIXES)}
    if mode == "named":
        token = (env.get("CLOUDFLARE_TUNNEL_TOKEN") or "").strip()
        if not token:
            raise RuntimeError("AI_TUTOR_TUNNEL_MODE=named needs the CLOUDFLARE_TUNNEL_TOKEN secret.")
        child_env["TUNNEL_TOKEN"] = token
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as handle:
        process = subprocess.Popen(cloudflared_command(mode, cloudflared, target), stdout=handle,
                                   stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                   start_new_session=True, env=child_env)
    (runtime_dir / "cloudflared.pid").write_text(str(process.pid))
    return process


def wait_for_registration(process: subprocess.Popen, log_path: Path, mode: str, timeout: float) -> str:
    """Quick mode: the trycloudflare URL once a connection is registered. Named mode: "" once registered."""
    deadline = time.time() + timeout
    url = ""
    while time.time() < deadline:
        text = log_path.read_text(errors="ignore") if log_path.exists() else ""
        if mode == "quick" and not url:
            url = find_quick_tunnel_url(text)
        if "Registered tunnel connection" in text and (url or mode == "named"):
            return url
        if process.poll() is not None:
            raise RuntimeError(f"cloudflared exited with code {process.returncode}; see {log_path}")
        time.sleep(1)
    if mode == "quick" and url:
        return url  # printed but not yet registered: same tolerance as the Kaggle notebook
    raise RuntimeError(f"cloudflared did not register within {timeout:.0f}s; see {log_path}")


def run(args, env=os.environ) -> int:
    runtime_dir = Path(args.runtime_dir)
    runtime_dir.mkdir(parents=True, exist_ok=True)
    status_path = runtime_dir / "gateway.json"
    chat_model = env.get("OLLAMA_CHAT_MODEL", "")
    embedding_model = env.get("OLLAMA_EMBEDDING_MODEL", "")
    gateway_url = (env.get("AI_TUTOR_GATEWAY_URL") or "").strip().rstrip("/")
    started = time.time()
    status = {"mode": args.mode, "public_url": "", "gateway_url": gateway_url, "tunnel_ready": False,
              "gateway_origin_updated": False, "public_health_ok": False, "gateway_health_ok": False,
              "started_at": started, "error": None}

    def save():
        status["elapsed_s"] = round(time.time() - started, 1)
        tmp = status_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(status, indent=2))
        os.replace(tmp, status_path)

    if args.mode == "none":
        log("AI_TUTOR_TUNNEL_MODE=none: no public entry point (use an SSH port forward).")
        save()
        return 0
    try:
        process = start_cloudflared(args.mode, args.cloudflared, args.target, runtime_dir, Path(args.log), env)
        log(f"Started cloudflared in {args.mode} mode (PID {process.pid}); registering while the app starts.")
        quick_url = wait_for_registration(process, Path(args.log), args.mode, args.register_timeout)
        public_url = quick_url if args.mode == "quick" else (env.get("AI_TUTOR_NAMED_TUNNEL_URL") or "").strip().rstrip("/")
        status.update(public_url=public_url, tunnel_ready=True, tunnel_registered_s=round(time.time() - started, 1))
        (runtime_dir / "cloudflared.url").write_text(public_url)
        save()
        if args.mode == "named" and not public_url:
            log("Set AI_TUTOR_NAMED_TUNNEL_URL to the tunnel's public hostname to verify it and point the Worker at it.")
    except Exception as error:
        status["error"] = str(error)
        save()
        log(f"ERROR: {error}")
        return 1

    credentials = kv_credentials(env)
    gateway_updated_at = None
    if public_url and gateway_url and credentials:
        if update_gateway_origin(public_url, credentials):
            gateway_updated_at = time.time()
            status["gateway_origin_updated"] = True
            log(f"{GATEWAY_KV_KEY} updated (Worker -> {args.mode} tunnel).")
        save()
    elif gateway_url and not credentials:
        log("CLOUDFLARE_API_TOKEN / CLOUDFLARE_ACCOUNT_ID / CLOUDFLARE_KV_NAMESPACE_ID missing: "
            "the Worker URL was not updated and may point at an old tunnel.")

    # The tunnel was registered early; the app itself becomes healthy only after start_kaggle.sh.
    local_ok = wait_for_health(args.target, chat_model, embedding_model, time.time() + args.app_timeout)
    status["local_health_ok"] = local_ok
    if public_url:
        status["public_health_ok"] = wait_for_health(public_url, chat_model, embedding_model, time.time() + 90)
    if status["gateway_origin_updated"]:
        deadline = max(gateway_updated_at + KV_PROPAGATION_SECONDS, time.time() + 15) + 45
        status["gateway_health_ok"] = wait_for_health(gateway_url, chat_model, embedding_model, deadline)
    status["public_ready_s"] = round(time.time() - started, 1)
    save()

    print("\n" + "=" * 72)
    if status["gateway_health_ok"]:
        print(f"  Permanent AI Tutor URL (verified): {gateway_url}")
    elif gateway_url:
        print(f"  Permanent gateway NOT verified: {gateway_url}")
    if public_url:
        print(f"  Tunnel URL ({args.mode}): {public_url}  health={'ok' if status['public_health_ok'] else 'NOT verified'}")
    print("=" * 72 + "\n", flush=True)
    verified = status["gateway_health_ok"] or status["public_health_ok"]
    return 0 if verified else 2


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run", help="start the tunnel, update the Worker and verify")
    run_parser.add_argument("--mode", choices=("quick", "named", "none"),
                            default=os.environ.get("AI_TUTOR_TUNNEL_MODE", "quick"))
    run_parser.add_argument("--target", default=f"http://127.0.0.1:{os.environ.get('PUBLIC_PORT', '7860')}")
    run_parser.add_argument("--cloudflared", default="cloudflared")
    run_parser.add_argument("--runtime-dir", required=True)
    run_parser.add_argument("--log", required=True)
    run_parser.add_argument("--register-timeout", type=float, default=90)
    run_parser.add_argument("--app-timeout", type=float, default=1800,
                            help="how long to wait for the local app (first boot pulls the models)")
    stop_parser = sub.add_parser("stop", help="stop the cloudflared started by `run`")
    stop_parser.add_argument("--runtime-dir", required=True)
    args = parser.parse_args(argv)
    if args.command == "stop":
        stop_cloudflared(Path(args.runtime_dir))
        return 0
    if not args.target.startswith(("http://127.0.0.1:", "http://localhost:")):
        parser.error("--target must be a loopback URL (nginx); internal services are never published")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
