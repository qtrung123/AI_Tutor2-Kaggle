"""CI stand-in for the `ollama` binary, so the RunPod image can be booted on a runner without a GPU and
without downloading any model. It is mounted into the container only by deployment/runpod/ci/smoke_test.sh
(never part of the image) and answers exactly what startup and /api/health use:

  ollama serve            HTTP server on OLLAMA_HOST (loopback): /api/tags, /api/embed, /api/embeddings,
                          /api/generate, /api/chat, /api/show, /api/ps, /api/version, /api/pull
  ollama list | ps        the configured models
  ollama pull <model>     succeeds (nothing is downloaded)
  ollama --version

Models reported: OLLAMA_CHAT_MODEL and OLLAMA_EMBEDDING_MODEL (plus FAKE_OLLAMA_EXTRA_MODELS, comma-separated).
Generation answers are a fixed text; this checks plumbing, never model quality.
"""
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

EMBEDDING_DIMENSIONS = int(os.environ.get("AI_TUTOR_EMBEDDING_DIMENSIONS", "1024"))


def models() -> list[str]:
    names = [os.environ.get("OLLAMA_CHAT_MODEL", ""), os.environ.get("OLLAMA_EMBEDDING_MODEL", "bge-m3")]
    names += os.environ.get("FAKE_OLLAMA_EXTRA_MODELS", "").split(",")
    return [name.strip() for name in names if name.strip()]


def vector(text: str) -> list[float]:
    seed = sum(map(ord, text)) or 1
    return [((seed * (index + 7)) % 997) / 997.0 for index in range(EMBEDDING_DIMENSIONS)]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        sys.stderr.write("[fake-ollama] " + fmt % args + "\n")

    def _json(self, payload, status=200):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        try:
            return json.loads(self.rfile.read(length) or b"{}")
        except ValueError:
            return {}

    def do_HEAD(self):
        self.send_response(200)
        self.end_headers()

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/tags":
            self._json({"models": [{"name": name, "model": name, "size": 1} for name in models()]})
        elif path == "/api/ps":
            self._json({"models": []})
        elif path == "/api/version":
            self._json({"version": "0.0.0-ci-fake"})
        elif path == "/":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"Ollama is running")
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):
        path = urlparse(self.path).path
        body = self._body()
        model = body.get("model") or body.get("name") or ""
        if path == "/api/embed":
            inputs = body.get("input") or ""
            inputs = inputs if isinstance(inputs, list) else [inputs]
            self._json({"model": model, "embeddings": [vector(str(text)) for text in inputs],
                        "total_duration": 1000000, "load_duration": 1000000})
        elif path == "/api/embeddings":
            self._json({"embedding": vector(str(body.get("prompt", "")))})
        elif path == "/api/generate":
            self._json({"model": model, "response": "OK", "done": True, "done_reason": "stop",
                        "total_duration": 1000000, "load_duration": 1000000, "eval_count": 1})
        elif path == "/api/chat":
            self._json({"model": model, "message": {"role": "assistant", "content": "OK"}, "done": True,
                        "done_reason": "stop"})
        elif path == "/api/show":
            if model in models():
                self._json({"details": {"family": "fake"}, "model_info": {}})
            else:
                self._json({"error": f"model '{model}' not found"}, 404)
        elif path == "/api/pull":
            self._json({"status": "success"})
        else:
            self._json({"error": "not found"}, 404)


def serve() -> None:
    target = urlparse(os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434"))
    host, port = target.hostname or "127.0.0.1", target.port or 11434
    print(f"[fake-ollama] listening on {host}:{port} with models {models()}", flush=True)
    ThreadingHTTPServer((host, port), Handler).serve_forever()


def main(argv: list[str]) -> int:
    command = argv[0] if argv else ""
    if command == "serve":
        serve()
    elif command == "list":
        print("NAME    ID    SIZE    MODIFIED")
        for name in models():
            print(f"{name}    fake    1 B    now")
    elif command == "ps":
        print("NAME    ID    SIZE    PROCESSOR    CONTEXT    UNTIL")
    elif command == "pull":
        print("success")
    elif command in ("--version", "-v", "version"):
        print("ollama version is 0.0.0-ci-fake")
    else:
        print(f"[fake-ollama] unsupported command: {' '.join(argv)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
