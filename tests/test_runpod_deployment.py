"""RunPod deployment: portable start_kaggle.sh paths, nginx parity with Kaggle, loopback-only services,
the Cloudflare gateway CLI, state backup/restore, the request-path check and the shell entry points.
Nothing here needs a GPU, Docker, Ollama or network access."""
import io
import json
import os
import re
import shutil
import socket
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deployment import cloudflare_gateway, request_path_check, runpod_state  # noqa: E402

RUNPOD = ROOT / "deployment" / "runpod"
STARTUP = (ROOT / "deployment" / "start_kaggle.sh").read_text(encoding="utf-8")
BASH = shutil.which("bash")
RUNPOD_SCRIPTS = sorted(RUNPOD.glob("*.sh"))
NEW_FILES = [*RUNPOD_SCRIPTS, RUNPOD / "Dockerfile", RUNPOD / "nginx.conf.template", RUNPOD / "constraints.txt",
             ROOT / "deployment" / "cloudflare_gateway.py", ROOT / "deployment" / "runpod_state.py",
             ROOT / "deployment" / "request_path_check.py", ROOT / ".dockerignore", ROOT / "RUNPOD_DEPLOYMENT.md",
             ROOT / ".gitattributes", ROOT / ".github" / "workflows" / "runpod-image.yml",
             ROOT / ".github" / "workflows" / "runpod-publish.yml",
             *sorted((RUNPOD / "ci").rglob("*.*")), *sorted((RUNPOD / "ci" / "bin").iterdir())]
WORKFLOW = ROOT / ".github" / "workflows" / "runpod-image.yml"
PUBLISH_WORKFLOW = ROOT / ".github" / "workflows" / "runpod-publish.yml"


def posix(path: Path) -> str:
    """A path Git Bash on Windows understands (C:/x -> /c/x); unchanged on Linux."""
    text = path.as_posix()
    if os.name == "nt" and re.match(r"^[A-Za-z]:/", text):
        text = f"/{text[0].lower()}{text[2:]}"
    return text


def run_bash(script: str, env: dict | None = None, timeout: int = 60) -> subprocess.CompletedProcess:
    # Without the test-isolation AI_TUTOR_* / OLLAMA_* values tests/conftest.py exports, so the scripts'
    # own defaults are what is checked.
    base = {key: value for key, value in os.environ.items() if not key.startswith(("AI_TUTOR_", "OLLAMA_"))}
    return subprocess.run([BASH, "-c", script], capture_output=True, text=True, timeout=timeout,
                          env={**base, **(env or {})})


def make_sqlite(path: Path, rows: int = 3) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE IF NOT EXISTS items (id INTEGER PRIMARY KEY, name TEXT)")
        connection.executemany("INSERT INTO items (name) VALUES (?)", [(f"row-{i}",) for i in range(rows)])
    connection.close()


def row_count(path: Path) -> int:
    connection = sqlite3.connect(path)
    try:
        return connection.execute("SELECT COUNT(*) FROM items").fetchone()[0]
    finally:
        connection.close()


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class StartKaggleStaysKaggleCompatibleTests(unittest.TestCase):
    def test_kaggle_paths_are_only_overridable_defaults(self):
        for line in STARTUP.splitlines():
            if "/kaggle/working" in line and not line.lstrip().startswith("#"):
                self.assertRegex(line, r'\$\{[A-Z_]+:-/kaggle/working[^}]*\}', line)
        self.assertIn('NGINX_CONF="${AI_TUTOR_NGINX_CONF:-$PROJECT_ROOT/deployment/nginx.kaggle.conf}"', STARTUP)
        self.assertIn('MANAGED_STATE_ROOT="${AI_TUTOR_MANAGED_STATE_ROOT:-/kaggle/working}"', STARTUP)
        self.assertIn('nginx -c "$NGINX_CONF"', STARTUP)
        self.assertIn('nginx -s stop -c "$NGINX_CONF"', STARTUP)

    def test_single_uvicorn_worker_on_loopback(self):
        [command] = [line for line in STARTUP.splitlines() if "uvicorn backend.main:app" in line]
        self.assertIn("--host 127.0.0.1", command)
        self.assertNotIn("--workers", command)
        self.assertIn("FRONTEND_HOST=127.0.0.1 node server.js", STARTUP)


@unittest.skipUnless(BASH, "bash is required")
class ChromaGuardTests(unittest.TestCase):
    """prepare_kaggle_chroma with a configurable managed root (Kaggle default: /kaggle/working)."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        helpers = STARTUP[STARTUP.index("log() {"):STARTUP.index('stage_started="$(now)"')]
        guard = STARTUP[STARTUP.index("prepare_kaggle_chroma() {"):STARTUP.index("# Ollama's own breakdown")]
        (self.tmp / "harness.sh").write_text("\n".join(["set -Eeuo pipefail", helpers, guard, "prepare_kaggle_chroma",
                                                       "echo HARNESS_DONE"]), encoding="utf-8", newline="\n")

    def run_guard(self, vectorstore: Path, root: Path, marker: str | None = None):
        vectorstore.mkdir(parents=True, exist_ok=True)
        if marker is not None:
            (vectorstore / ".embedding_model").write_text(marker + "\n")
        env = {"AI_TUTOR_VECTORSTORE_DIR": posix(vectorstore), "MANAGED_STATE_ROOT": posix(root),
               "OLLAMA_EMBEDDING_MODEL": "bge-m3", "REBUILD_CHROMA_ON_EMBEDDING_CHANGE": "1",
               "AI_TUTOR_DATABASE_PATH": posix(self.tmp / "missing.db")}
        exports = "".join(f"export {key}='{value}'\n" for key, value in env.items())
        return run_bash(f"{exports}source '{posix(self.tmp / 'harness.sh')}'")

    def test_vectorstore_inside_the_managed_root_is_prepared(self):
        result = self.run_guard(self.tmp / "state" / "vectorstore", self.tmp / "state")
        self.assertIn("HARNESS_DONE", result.stdout, result.stdout + result.stderr)
        self.assertEqual((self.tmp / "state" / "vectorstore" / ".embedding_model").read_text().strip(), "bge-m3")

    def test_vectorstore_outside_the_managed_root_is_refused(self):
        result = self.run_guard(self.tmp / "elsewhere" / "vectorstore", self.tmp / "state")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Refusing to manage Chroma outside", result.stdout + result.stderr)

    def test_a_sibling_with_the_same_prefix_is_not_inside_the_root(self):
        result = self.run_guard(self.tmp / "state-other" / "vectorstore", self.tmp / "state")
        self.assertIn("Refusing to manage Chroma outside", result.stdout + result.stderr)

    def test_embedding_change_moves_the_old_store_aside_inside_the_root(self):
        vectorstore = self.tmp / "state" / "vectorstore"
        result = self.run_guard(vectorstore, self.tmp / "state", marker="nomic-embed-text")
        self.assertIn("HARNESS_DONE", result.stdout, result.stdout + result.stderr)
        backups = list((self.tmp / "state").glob("vectorstore.backup-*"))
        self.assertEqual(len(backups), 1)
        self.assertEqual((backups[0] / ".embedding_model").read_text().strip(), "nomic-embed-text")


class NginxParityTests(unittest.TestCase):
    def test_runpod_template_renders_to_the_kaggle_config(self):
        def body(text):
            return [line for line in text.splitlines() if line.strip() and not line.lstrip().startswith("#")]
        rendered = (RUNPOD / "nginx.conf.template").read_text(encoding="utf-8")
        for name, value in {"RUNTIME_DIR": "/kaggle/working/ai-tutor-runtime", "LOG_DIR": "/kaggle/working/ai-tutor-logs",
                            "PUBLIC_PORT": "7860", "BACKEND_PORT": "8000", "FRONTEND_PORT": "3000"}.items():
            rendered = rendered.replace(f"@{name}@", value)
        self.assertNotIn("@", "".join(body(rendered)).replace("$http_upgrade", ""))
        kaggle = (ROOT / "deployment" / "nginx.kaggle.conf").read_text(encoding="utf-8")
        self.assertEqual(body(rendered), body(kaggle))

    def test_nginx_only_listens_on_loopback(self):
        template = (RUNPOD / "nginx.conf.template").read_text(encoding="utf-8")
        self.assertEqual(re.findall(r"^\s*listen\s+(\S+);", template, re.M), ["127.0.0.1:@PUBLIC_PORT@"])


class DeploymentFilesTests(unittest.TestCase):
    def test_dockerfile_pins_every_base_and_publishes_no_port(self):
        dockerfile = (RUNPOD / "Dockerfile").read_text(encoding="utf-8")
        defaults = dict(re.findall(r"^ARG (\w+)=(\S+)$", dockerfile, re.M))
        for name in ("UBUNTU_TAG", "OLLAMA_VERSION", "CLOUDFLARED_VERSION", "NODE_VERSION"):
            self.assertRegex(defaults[name], r"\d", name)
            self.assertNotIn("latest", defaults[name])
        for image in re.findall(r"^FROM (\S+)", dockerfile, re.M):
            self.assertRegex(image, r":\$\{\w+\}(-[\w-]+)?@\$\{\w+_DIGEST\}$", image)   # tag AND digest
        for name in ("UBUNTU_DIGEST", "OLLAMA_DIGEST", "CLOUDFLARED_DIGEST", "NODE_DIGEST"):
            self.assertRegex(defaults[name], r"^sha256:[0-9a-f]{64}$", name)
        # The commit label comes last so a new commit does not invalidate the cached layers before it.
        self.assertGreater(dockerfile.index("ARG GIT_SHA"), dockerfile.index("COPY . /opt/ai-tutor/app"))
        self.assertIn('org.opencontainers.image.revision="${GIT_SHA}"', dockerfile)
        self.assertRegex(dockerfile, r"pip install pip==\d")
        self.assertNotRegex(dockerfile, r"(?m)^EXPOSE")
        self.assertIn('ENTRYPOINT ["/usr/bin/tini", "--"]', dockerfile)   # SIGTERM to start.sh only
        self.assertIn("deployment/runpod/start.sh", dockerfile)
        self.assertIn("-c /opt/ai-tutor/build/constraints.txt", dockerfile)
        # Built from a Windows checkout the scripts are CRLF; bash in the image must get LF.
        copy_app = dockerfile.index("COPY . /opt/ai-tutor/app")
        self.assertIn("sed -i 's/\\r$//'", dockerfile[copy_app:])
        self.assertLess(dockerfile.index("sed -i 's/\\r$//'", copy_app), dockerfile.index("chmod +x", copy_app))

    def test_constraints_cover_every_requirement(self):
        requirements = {re.split(r"[<>=\[]", line)[0].strip().lower()
                        for line in (ROOT / "requirements.txt").read_text().splitlines() if line.strip()}
        pinned = {line.split("==")[0].lower() for line in (RUNPOD / "constraints.txt").read_text().splitlines()
                  if "==" in line and not line.startswith("#")}
        self.assertEqual(requirements - pinned - {"psycopg"}, set())
        self.assertIn("psycopg", pinned)

    @staticmethod
    def docker_context(paths: list[str]) -> set[str]:
        """The subset of `paths` a .dockerignore lets into the build context (Docker semantics: the last
        matching rule wins; a rule also matches everything below a matching directory)."""
        rules = []
        for line in (ROOT / ".dockerignore").read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            negate = line.startswith("!")
            pattern = line.lstrip("!").strip("/")
            regex = ""
            for index, part in enumerate(pattern.split("/")):
                if part == "**":
                    regex += "(?:[^/]+/)*"
                    continue
                piece = re.escape(part).replace(r"\*", "[^/]*").replace(r"\?", "[^/]")
                regex += piece + ("/" if index < len(pattern.split("/")) - 1 else "")
            rules.append((re.compile(f"^{regex}(?:/.*)?$"), negate))
        included = set()
        for path in paths:
            keep = True
            for regex, negate in rules:
                if regex.match(path):
                    keep = negate
            if keep:
                included.add(path)
        return included

    def test_dockerignore_admits_only_runtime_code(self):
        tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True).stdout.split()
        local = [".env.local", ".env", "note.txt", "indexed_files.json", "data/conversations.db",
                 "data/users/u1/lecture.pdf", "vectorstore/chroma.sqlite3", ".venv/bin/python", ".git/config",
                 "backend/__pycache__/main.cpython-313.pyc", "backend/data/x.db", "frontend/node_modules/a/index.js",
                 "deployment/kaggle.json", "deployment/.env.local", "frontend/.env", "model.gguf",
                 "deployment/runpod/ci/fake_ollama.py", "backend/secret.pem", "cloudflare_gateway_cell.py"]
        context = self.docker_context(tracked + local)
        self.assertEqual(context & set(local), set())
        for required in ("backend/main.py", "frontend/index.html", "frontend/server.js", "prompts/chat/rag_answer.txt",
                         "config.py", "requirements.txt", "deployment/start_kaggle.sh", "deployment/kaggle_persist.py",
                         "deployment/runpod/constraints.txt", "deployment/runpod/nginx.conf.template"):
            if required in tracked or (ROOT / required).exists():
                self.assertIn(required, self.docker_context([required]), required)
        for path in context:
            self.assertFalse(path.startswith(("tests/", "docs/", ".git")), path)
            self.assertNotRegex(path, r"\.(db|sqlite3?|gguf|pem|key|log|ipynb)$|(^|/)\.env", path)

    def test_new_files_hardcode_no_account_url_or_credential(self):
        notebook = (ROOT / "kaggle_run_ollama_cloudflare.ipynb").read_text(encoding="utf-8")
        account_urls = set(re.findall(r"https://[a-z0-9-]+\.[a-z0-9-]+\.workers\.dev", notebook))
        dataset_owner = re.search(r'STATE_DATASET_SLUG = \\"([^/\\]+)/', notebook)
        for path in NEW_FILES:
            text = path.read_text(encoding="utf-8")
            for url in account_urls:
                self.assertNotIn(url, text, path)
            if dataset_owner:
                self.assertNotIn(dataset_owner.group(1), text, path)
            self.assertNotRegex(text, r"(?i)(api[_-]?token|secret|key)\s*=\s*['\"][A-Za-z0-9_\-]{20,}", path)

    def test_ci_builds_and_smoke_tests_without_secrets_or_a_registry_push(self):
        workflow = WORKFLOW.read_text(encoding="utf-8")
        self.assertIn("bash deployment/runpod/ci/build_image.sh", workflow)
        self.assertIn("docker build", (RUNPOD / "ci" / "build_image.sh").read_text(encoding="utf-8"))
        self.assertIn("bash deployment/runpod/ci/smoke_test.sh", workflow)
        self.assertNotIn("secrets.", workflow)
        self.assertNotRegex(workflow, r"docker (push|login)|push:\s*true|build-push-action|packages: write")
        self.assertRegex(workflow, r"permissions:\s*\n\s*contents: read")
        smoke = (RUNPOD / "ci" / "smoke_test.sh").read_text(encoding="utf-8")
        self.assertNotRegex(smoke, r"docker run[^\n]*\s(-p|--publish)\s")
        self.assertNotIn("docker push", smoke)
        # The documented first-boot migration is exactly what CI runs.
        docs = (ROOT / "RUNPOD_DEPLOYMENT.md").read_text(encoding="utf-8")
        for command in ("stop.sh --no-backup", "setup.sh --from-kaggle-dataset", "start.sh --services-only"):
            self.assertIn(command, docs)
            self.assertIn(command, smoke)
        migration = smoke[smoke.index('step "5.'):smoke.index('step "6.')]
        self.assertLess(migration.index("stop.sh --no-backup"), migration.index("setup.sh --from-kaggle-dataset"))
        self.assertLess(migration.index("setup.sh --from-kaggle-dataset"), migration.index("start.sh --services-only"))

    def test_publish_is_manual_gated_and_pushes_only_the_smoke_tested_image(self):
        import yaml
        text = PUBLISH_WORKFLOW.read_text(encoding="utf-8")
        workflow = yaml.safe_load(text)
        self.assertEqual(list(workflow[True]), ["workflow_dispatch"])          # never on push / PR / schedule
        self.assertEqual(workflow["permissions"], {"contents": "read"})
        job = workflow["jobs"]["publish"]
        self.assertEqual(job["permissions"], {"contents": "read", "packages": "write"})
        runs = "\n".join(step.get("run", "") for step in job["steps"])
        self.assertIn('== "publish"', runs)
        self.assertIn('== "refs/heads/main"', runs)
        order = [runs.index(marker) for marker in ("build_image.sh", "smoke_test.sh", "docker login ghcr.io", "publish_image.sh")]
        self.assertEqual(order, sorted(order))
        self.assertIn("--password-stdin", runs)
        self.assertNotRegex(text, r":latest\b|secrets\.(?!GITHUB_TOKEN\b)")
        self.assertIn("docker logout ghcr.io", runs)
        self.assertIn('tags=("sha-$revision")', (RUNPOD / "ci" / "publish_image.sh").read_text(encoding="utf-8"))
        # Every action in both workflows is pinned to a full commit SHA.
        for path in (WORKFLOW, PUBLISH_WORKFLOW):
            for ref in re.findall(r"uses:\s*(\S+)", path.read_text(encoding="utf-8")):
                self.assertRegex(ref, r"@[0-9a-f]{40}$", f"{path.name}: {ref}")

    def test_shell_scripts_are_lf_in_git(self):
        result = subprocess.run(["git", "check-attr", "eol", "--", "deployment/start_kaggle.sh", "deployment/runpod/start.sh",
                                 "deployment/runpod/ci/bin/ollama", "deployment/runpod/ci/bin/kaggle",
                                 "deployment/runpod/Dockerfile", "deployment/nginx.kaggle.conf",
                                 "deployment/runpod/nginx.conf.template"], cwd=ROOT, capture_output=True, text=True)
        lines = result.stdout.strip().splitlines()
        self.assertEqual(len(lines), 7, result.stdout + result.stderr)
        for line in lines:
            self.assertTrue(line.endswith("eol: lf"), line)

    def test_stop_order_drains_traffic_before_the_backend_and_backs_up_last(self):
        stop = (RUNPOD / "stop.sh").read_text(encoding="utf-8")
        order = [stop.index(marker) for marker in ("cloudflare_gateway.py\" stop", "stop_pid nginx", "stop_pid backend",
                                                   "stop_pid frontend", "stop_pid ollama", "backup.sh")]
        self.assertEqual(order, sorted(order))

    def test_entrypoint_starts_the_tunnel_before_the_services_and_handles_sigterm(self):
        start = (RUNPOD / "start.sh").read_text(encoding="utf-8")
        self.assertLess(start.index("cloudflare_gateway.py\" run"), start.index("deployment/start_kaggle.sh\""))
        self.assertIn('AI_TUTOR_NGINX_CONF="$nginx_conf"', start)
        self.assertIn("trap graceful_shutdown TERM INT", start)
        self.assertIn("mountpoint -q", start)

    def test_env_matches_the_kaggle_notebook_models(self):
        env = (RUNPOD / "env.sh").read_text(encoding="utf-8")
        notebook = json.loads((ROOT / "kaggle_run_ollama_cloudflare.ipynb").read_text(encoding="utf-8"))
        config = "".join(notebook["cells"][1]["source"])
        for name in ("OLLAMA_CHAT_MODEL", "OLLAMA_DEFAULT_GENERATION_MODEL", "OLLAMA_EMBEDDING_MODEL", "AI_TUTOR_VISION_MODEL"):
            value = re.search(rf'^{name} = "([^"]+)"', config, re.M).group(1)
            self.assertIn(f'{name}:-{value}}}', env, name)


@unittest.skipUnless(BASH, "bash is required")
class ShellScriptTests(unittest.TestCase):
    def test_every_script_parses(self):
        for script in [*RUNPOD_SCRIPTS, ROOT / "deployment" / "start_kaggle.sh"]:
            result = subprocess.run([BASH, "-n", posix(script)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, f"{script.name}: {result.stderr}")

    def test_env_forces_loopback_ollama_and_volume_paths(self):
        result = run_bash(f"export OLLAMA_HOST=0.0.0.0:11434 AI_TUTOR_HOME=/workspace/ai-tutor; "
                          f"source '{posix(RUNPOD / 'env.sh')}'; "
                          'echo "$OLLAMA_HOST|$AI_TUTOR_DATABASE_PATH|$AI_TUTOR_VECTORSTORE_DIR|$OLLAMA_MODELS|'
                          '$AI_TUTOR_MANAGED_STATE_ROOT|$AI_TUTOR_ALLOW_SQLITE|$AI_TUTOR_RUNTIME_DIR"')
        self.assertEqual(result.stdout.strip().split("|"), [
            "http://127.0.0.1:11434", "/workspace/ai-tutor/state/data/conversations.db",
            "/workspace/ai-tutor/state/vectorstore", "/workspace/ai-tutor/ollama/models",
            "/workspace/ai-tutor/state", "1", "/run/ai-tutor"])

    def test_start_refuses_to_run_without_a_persistent_volume(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        result = run_bash(f"bash '{posix(RUNPOD / 'start.sh')}' --services-only",
                          {"AI_TUTOR_HOME": posix(tmp / "ai-tutor"), "AI_TUTOR_RUNTIME_DIR": posix(tmp / "run"),
                           "AI_TUTOR_LOG_DIR": posix(tmp / "logs")})
        self.assertEqual(result.returncode, 1)
        self.assertIn("is not a mounted volume", result.stdout)
        self.assertFalse((tmp / "ai-tutor" / "state").exists())

    def test_start_rejects_an_unknown_tunnel_mode(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        result = run_bash(f"bash '{posix(RUNPOD / 'start.sh')}' --services-only",
                          {"AI_TUTOR_HOME": posix(tmp / "ai-tutor"), "AI_TUTOR_RUNTIME_DIR": posix(tmp / "run"),
                           "AI_TUTOR_LOG_DIR": posix(tmp / "logs"), "AI_TUTOR_ALLOW_EPHEMERAL": "1",
                           "AI_TUTOR_TUNNEL_MODE": "public"})
        self.assertEqual(result.returncode, 1)
        self.assertIn("must be quick, named or none", result.stdout)

    def run_healthcheck_with_listeners(self, ollama_address: str) -> subprocess.CompletedProcess:
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        bin_dir = tmp / "bin"
        bin_dir.mkdir()
        fakes = {
            # `ss -ltnH "sport = :PORT"`: one listener per port, Ollama on the address under test.
            "ss": '#!/usr/bin/env bash\nport="${@: -1}"; port="${port##*:}"\n'
                  f'if [[ "$port" == 11434 ]]; then addr="{ollama_address}"; elif [[ "$port" == 8001 ]]; then exit 0; '
                  'else addr="127.0.0.1"; fi\necho "LISTEN 0 511 $addr:$port 0.0.0.0:*"\n',
            "curl": "#!/usr/bin/env bash\nexit 0\n",
            "nvidia-smi": "#!/usr/bin/env bash\necho 'NVIDIA L4, 0 MiB, 23034 MiB'\n",
            "ollama": "#!/usr/bin/env bash\necho NAME\n",
            "df": "#!/usr/bin/env bash\necho 'Filesystem 1K-blocks Used Available Use% Mounted'\necho 'vol 100000000 1000 90000000 1% /workspace'\n",
        }
        for name, body in fakes.items():
            (bin_dir / name).write_text(body, encoding="utf-8", newline="\n")
            (bin_dir / name).chmod(0o755)
        return run_bash(f"export PATH='{posix(bin_dir)}':\"$PATH\"; bash '{posix(RUNPOD / 'healthcheck.sh')}' --quick",
                        {"AI_TUTOR_HOME": posix(tmp / "ai-tutor"), "AI_TUTOR_RUNTIME_DIR": posix(tmp / "run")})

    def test_healthcheck_accepts_loopback_listeners(self):
        result = self.run_healthcheck_with_listeners("127.0.0.1")
        self.assertIn(":11434 on 127.0.0.1", result.stdout)
        self.assertIn("HEALTH: ok", result.stdout, result.stdout + result.stderr)
        self.assertEqual(result.returncode, 0)

    def test_healthcheck_fails_when_ollama_is_published(self):
        result = self.run_healthcheck_with_listeners("0.0.0.0")
        self.assertIn("[FAIL] :11434 listens beyond loopback", result.stdout)
        self.assertEqual(result.returncode, 1)

    def test_stop_terminates_the_recorded_services(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        runtime = posix(tmp / "run")
        script = (f"mkdir -p '{runtime}'\n"
                  "for name in backend frontend ollama; do sleep 30 & echo $! >\"" + runtime + "/$name.pid\"; done\n"
                  f"pids=\"$(cat '{runtime}'/*.pid)\"\n"
                  f"bash '{posix(RUNPOD / 'stop.sh')}' --no-backup\n"
                  "for pid in $pids; do kill -0 \"$pid\" 2>/dev/null && echo \"ALIVE $pid\"; done; echo STOP_DONE\n")
        result = run_bash(script, {"AI_TUTOR_RUNTIME_DIR": runtime, "AI_TUTOR_APP_DIR": posix(ROOT),
                                   "AI_TUTOR_HOME": posix(tmp / "ai-tutor")})
        self.assertIn("STOP_DONE", result.stdout, result.stdout + result.stderr)
        self.assertNotIn("ALIVE", result.stdout)
        self.assertIn("safe to Stop the Pod", result.stdout)
        self.assertEqual(list((tmp / "run").glob("*.pid")), [])

    def test_stop_quits_nginx_gracefully_even_though_it_removes_its_own_pid_file(self):
        """Regression (first CI run): nginx deletes nginx.pid while exiting; stop.sh must not abort on it."""
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        runtime = posix(tmp / "run")
        fake_nginx = (f"trap 'touch \"{runtime}/got-quit\"; rm -f \"{runtime}/nginx.pid\"; exit 0' QUIT; "
                      "while :; do sleep 0.1; done")
        # set -m: without job control a background job starts with SIGQUIT ignored (POSIX) and could not trap it.
        script = (f"mkdir -p '{runtime}'\nset -m\n"
                  f"bash -c '{fake_nginx.replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}' &\n"
                  f"echo $! >'{runtime}/nginx.pid'\n"
                  f"echo not-a-pid >'{runtime}/vllm.pid'\n"   # garbage and missing pid files are skipped
                  "sleep 0.3\n"
                  f"bash '{posix(RUNPOD / 'stop.sh')}' --no-backup; echo \"STOP_EXIT=$?\"\n")
        result = run_bash(script, {"AI_TUTOR_RUNTIME_DIR": runtime, "AI_TUTOR_APP_DIR": posix(ROOT),
                                   "AI_TUTOR_HOME": posix(tmp / "ai-tutor")})
        self.assertIn("STOP_EXIT=0", result.stdout, result.stdout + result.stderr)
        self.assertTrue((tmp / "run" / "got-quit").exists(), "nginx must receive QUIT (graceful), not TERM")
        self.assertNotIn("did not exit", result.stdout)
        self.assertIn("safe to Stop the Pod", result.stdout)


class PublishImageScriptTests(unittest.TestCase):
    """deployment/runpod/ci/publish_image.sh against fake `docker` and `curl` (no registry, no network)."""
    REVISION = "0123456789abcdef0123456789abcdef01234567"
    REPO = "ghcr.io/owner/ai-tutor-runpod"
    FAKE_DOCKER = r'''#!/usr/bin/env bash
echo "docker $*" >>"$FAKE_STATE/calls"
case "$1 ${2:-}" in
  "image inspect")
    if [[ "$4" == *revision* ]]; then echo "$FAKE_REVISION"; else echo "${5%%:*}@sha256:$(printf 'a%.0s' {1..64})"; fi ;;
  "manifest inspect") [[ " ${FAKE_EXISTING:-} " == *" $3 "* ]] ;;
  "tag "*) ;;
  "push "*) echo "$2" >>"$FAKE_STATE/pushed"; [[ "${FAKE_PUBLIC_AFTER_PUSH:-0}" == 1 ]] && touch "$FAKE_STATE/public"; true ;;
  *) echo "fake docker: unexpected $*" >&2; exit 9 ;;
esac
'''
    FAKE_CURL = r'''#!/usr/bin/env bash
for arg in "$@"; do
  case "$arg" in
    *"/token?"*) echo '{"token":"anonymous"}'; exit 0 ;;
    *"/manifests/"*) if [[ -e "$FAKE_STATE/public" ]]; then echo 200; else echo 401; fi; exit 0 ;;
  esac
done
exit 7
'''

    def publish(self, *args, revision=REVISION, existing="", public_before=False, public_after=False):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        (tmp / "bin").mkdir()
        (tmp / "state").mkdir()
        for name, body in (("docker", self.FAKE_DOCKER), ("curl", self.FAKE_CURL)):
            (tmp / "bin" / name).write_text(body, encoding="utf-8", newline="\n")
        if public_before:
            (tmp / "state" / "public").touch()
        quoted = " ".join(f"'{arg}'" for arg in args)
        script = (f"chmod +x '{posix(tmp / 'bin')}'/*; export PATH='{posix(tmp / 'bin')}':\"$PATH\"\n"
                  f"bash '{posix(RUNPOD / 'ci' / 'publish_image.sh')}' {quoted}; echo \"EXIT=$?\"\n")
        result = run_bash(script, {"FAKE_STATE": posix(tmp / "state"), "FAKE_REVISION": revision,
                                   "FAKE_EXISTING": existing, "FAKE_PUBLIC_AFTER_PUSH": "1" if public_after else "0",
                                   "PUBLISH_OUT_DIR": posix(tmp / "out")})
        pushed_file = tmp / "state" / "pushed"
        pushed = pushed_file.read_text().split() if pushed_file.exists() else []
        ref_file = tmp / "out" / "image-ref.txt"
        return result.stdout + result.stderr, pushed, ref_file.read_text().strip() if ref_file.exists() else ""

    def test_pushes_commit_and_version_tags_and_reports_the_digest(self):
        output, pushed, ref = self.publish("local:img", self.REPO, "v1.0.0")
        self.assertIn("EXIT=0", output, output)
        self.assertEqual(pushed, [f"{self.REPO}:sha-{self.REVISION}", f"{self.REPO}:v1.0.0"])
        self.assertRegex(ref, rf"^{re.escape(self.REPO)}@sha256:[0-9a-f]{{64}}$")
        self.assertIn("anonymous pull", output)
        self.assertNotIn("latest", " ".join(pushed))

    def test_refuses_to_overwrite_an_existing_tag(self):
        output, pushed, _ = self.publish("local:img", self.REPO, "v1.0.0", existing=f"{self.REPO}:v1.0.0")
        self.assertIn("already exists", output)
        self.assertNotIn("EXIT=0", output)
        self.assertEqual(pushed, [])

    def test_refuses_to_push_into_a_public_package(self):
        output, pushed, _ = self.publish("local:img", self.REPO, public_before=True)
        self.assertIn("publicly pullable", output)
        self.assertEqual(pushed, [])

    def test_fails_loudly_when_the_new_package_turns_out_public(self):
        output, pushed, ref = self.publish("local:img", self.REPO, public_after=True)
        self.assertIn("is PUBLIC", output)
        self.assertNotIn("EXIT=0", output)
        self.assertEqual(ref, "")

    def test_rejects_bad_input_and_untraceable_images(self):
        for args, kwargs, message in ((("local:img", self.REPO, "1.0"), {}, "v1.2.3"),
                                      (("local:img", "ghcr.io/Owner/X"), {}, "lowercase"),
                                      (("local:img", "docker.io/owner/x"), {}, "invalid repository"),
                                      (("local:img", self.REPO), {"revision": "unknown"}, "no commit label")):
            output, pushed, _ = self.publish(*args, **kwargs)
            self.assertIn(message, output)
            self.assertEqual(pushed, [], args)


class FakeResponse(io.BytesIO):
    def __init__(self, body: bytes, status: int = 200, cookies=()):
        super().__init__(body)
        self.status = status
        self.headers = mock.Mock(get_all=lambda name: list(cookies))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class CloudflareGatewayTests(unittest.TestCase):
    CREDENTIALS = ("tok-SECRET-123", "acct-456", "ns-789")

    def test_finds_the_quick_tunnel_url_but_not_the_api_host(self):
        log = "INF https://api.trycloudflare.com\nINF |  https://brave-cat-12.trycloudflare.com  |\n"
        self.assertEqual(cloudflare_gateway.find_quick_tunnel_url(log), "https://brave-cat-12.trycloudflare.com")
        self.assertEqual(cloudflare_gateway.find_quick_tunnel_url("nothing yet"), "")

    def test_kv_update_puts_the_origin(self):
        seen = {}

        def opener(request, timeout):
            seen.update(url=request.full_url, method=request.get_method(), data=request.data,
                        auth=request.get_header("Authorization"))
            return FakeResponse(b'{"success": true}')
        self.assertTrue(cloudflare_gateway.update_gateway_origin("https://x.trycloudflare.com", self.CREDENTIALS, opener))
        self.assertEqual(seen["method"], "PUT")
        self.assertTrue(seen["url"].endswith("/accounts/acct-456/storage/kv/namespaces/ns-789/values/ORIGIN_URL"))
        self.assertEqual(seen["data"], b"https://x.trycloudflare.com")

    def test_kv_failure_never_prints_a_credential(self):
        def opener(request, timeout):
            raise urllib.error.HTTPError(request.full_url, 403, "Forbidden", {},
                                         io.BytesIO(b"denied for tok-SECRET-123 on acct-456"))
        with mock.patch("builtins.print") as printed:
            self.assertFalse(cloudflare_gateway.update_gateway_origin("https://x", self.CREDENTIALS, opener))
        output = " ".join(str(call) for call in printed.call_args_list)
        self.assertIn("403", output)
        self.assertNotIn("tok-SECRET-123", output)
        self.assertNotIn("acct-456", output)

    def test_named_tunnel_token_is_passed_by_environment_not_argv(self):
        command = cloudflare_gateway.cloudflared_command("named", "cloudflared", "http://127.0.0.1:7860")
        self.assertEqual(command, ["cloudflared", "tunnel", "--no-autoupdate", "run"])
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        env = {"CLOUDFLARE_TUNNEL_TOKEN": "named-token", "CLOUDFLARE_API_TOKEN": "api", "KAGGLE_KEY": "k",
               "GOOGLE_CLIENT_SECRET": "g", "PATH": "/usr/bin"}
        with mock.patch.object(cloudflare_gateway.subprocess, "Popen") as popen:
            popen.return_value.pid = 4242
            cloudflare_gateway.start_cloudflared("named", "cloudflared", "http://127.0.0.1:7860", tmp, tmp / "cf.log", env)
        argv, kwargs = popen.call_args.args[0], popen.call_args.kwargs
        self.assertNotIn("named-token", " ".join(argv))
        self.assertEqual(kwargs["env"], {"PATH": "/usr/bin", "TUNNEL_TOKEN": "named-token"})
        self.assertEqual((tmp / "cloudflared.pid").read_text(), "4242")

    def test_named_mode_without_a_token_fails_clearly(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        with self.assertRaisesRegex(RuntimeError, "CLOUDFLARE_TUNNEL_TOKEN"):
            cloudflare_gateway.start_cloudflared("named", "cloudflared", "http://127.0.0.1:7860", tmp, tmp / "cf.log", {})

    def test_health_requires_this_deployments_models(self):
        good = {"status": "ok", "chat_model": "qwen", "embedding_model": "bge-m3"}
        self.assertTrue(cloudflare_gateway.health_ok(good, "qwen", "bge-m3"))
        self.assertFalse(cloudflare_gateway.health_ok({**good, "chat_model": "other"}, "qwen", "bge-m3"))
        self.assertFalse(cloudflare_gateway.health_ok({**good, "status": "degraded"}, "qwen", "bge-m3"))

    def test_wait_for_health_retries_until_the_deadline(self):
        clock = iter([0, 5, 10, 15, 20])
        calls = []

        def opener(request, timeout):
            calls.append(request.full_url)
            raise urllib.error.URLError("refused")
        self.assertFalse(cloudflare_gateway.wait_for_health("http://127.0.0.1:7860", "q", "e", deadline=10,
                                                            opener=opener, sleep=lambda s: None, clock=lambda: next(clock)))
        self.assertEqual(len(calls), 3)
        self.assertTrue(calls[0].endswith("/api/health"))

    def test_target_must_be_loopback(self):
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            cloudflare_gateway.main(["run", "--mode", "quick", "--target", "http://0.0.0.0:11434",
                                     "--runtime-dir", "x", "--log", "y"])


class StateBackupRestoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.state = self.tmp / "state"
        self.backups = self.tmp / "backups"
        make_sqlite(self.state / "data" / "conversations.db", rows=5)
        make_sqlite(self.state / "vectorstore" / "chroma.sqlite3", rows=2)
        (self.state / "data" / "users" / "u1").mkdir(parents=True)
        (self.state / "data" / "users" / "u1" / "lecture.pdf").write_bytes(b"%PDF-1.4 test")
        (self.state / "data" / "quiz_model_benchmark_results.json").write_text("{}")
        (self.state / "data" / "conversations.db-journal").write_bytes(b"stale")
        self.port = free_port()
        self.quiet = mock.patch("builtins.print")
        self.quiet.start()
        self.addCleanup(self.quiet.stop)

    def test_backup_is_a_verified_archive_without_journals(self):
        archive = runpod_state.backup(self.state, self.backups, keep=5, label="Manual Test")
        self.assertRegex(archive.name, r"^ai-tutor-state-\d{8}T\d{6}Z-manual-test\.tar\.gz$")
        self.assertTrue(Path(str(archive) + ".sha256").exists())
        with tarfile.open(archive) as handle:
            names = handle.getnames()
        self.assertIn("data/conversations.db", names)
        self.assertIn("data/users/u1/lecture.pdf", names)
        self.assertIn("data/quiz_model_benchmark_results.json", names)
        self.assertIn("vectorstore/chroma.sqlite3", names)
        self.assertNotIn("data/conversations.db-journal", names)
        self.assertEqual([path.name for path in self.backups.iterdir() if path.name.startswith(".staging")], [])

    def test_restore_swaps_state_and_keeps_the_previous_copy(self):
        archive = runpod_state.backup(self.state, self.backups, keep=5)
        make_sqlite(self.state / "data" / "conversations.db", rows=10)          # changed after the backup
        aside = runpod_state.restore(self.state, archive, "", self.port)
        self.assertEqual(row_count(self.state / "data" / "conversations.db"), 5)
        self.assertEqual(row_count(aside / "data" / "conversations.db"), 15)
        self.assertTrue((self.state / "data" / "users" / "u1" / "lecture.pdf").exists())
        self.assertEqual(runpod_state.verify(self.state), [])

    def test_restore_is_refused_while_the_backend_listens(self):
        archive = runpod_state.backup(self.state, self.backups, keep=5)
        with socket.socket() as server:
            server.bind(("127.0.0.1", 0))
            server.listen()
            with self.assertRaisesRegex(RuntimeError, "stop.sh"):
                runpod_state.restore(self.state, archive, "", server.getsockname()[1])
        self.assertEqual(row_count(self.state / "data" / "conversations.db"), 5)

    def test_a_corrupted_backup_is_refused_and_live_state_is_untouched(self):
        bad = self.tmp / "bad"
        (bad / "data").mkdir(parents=True)
        (bad / "data" / "conversations.db").write_bytes(b"SQLite format 3\x00" + b"\x00" * 200)
        archive = self.backups / "ai-tutor-state-20260101T000000Z.tar.gz"
        self.backups.mkdir()
        with tarfile.open(archive, "w:gz") as handle:
            handle.add(bad / "data", arcname="data")
        with self.assertRaisesRegex(RuntimeError, "not usable"):
            runpod_state.restore(self.state, archive, "", self.port)
        self.assertEqual(row_count(self.state / "data" / "conversations.db"), 5)
        self.assertEqual(list(self.state.glob("pre-restore-*")), [])

    def test_archive_path_traversal_is_refused(self):
        self.backups.mkdir()
        archive = self.backups / "ai-tutor-state-20260101T000000Z.tar.gz"
        with tarfile.open(archive, "w:gz") as handle:
            info = tarfile.TarInfo("../escape.txt")
            info.size = 1
            handle.addfile(info, io.BytesIO(b"x"))
        with self.assertRaisesRegex(RuntimeError, "unsafe entry"):
            runpod_state.restore(self.state, archive, "", self.port)
        self.assertFalse((self.tmp / "escape.txt").exists())

    def test_a_checksum_mismatch_is_refused(self):
        archive = runpod_state.backup(self.state, self.backups, keep=5)
        Path(str(archive) + ".sha256").write_text("0" * 64 + "  x\n")
        with self.assertRaisesRegex(RuntimeError, "checksum mismatch"):
            runpod_state.restore(self.state, archive, "", self.port)

    def test_prune_keeps_the_newest_and_only_touches_its_own_archives(self):
        self.backups.mkdir()
        for stamp in ("20260101T000000Z", "20260102T000000Z", "20260103T000000Z"):
            (self.backups / f"ai-tutor-state-{stamp}.tar.gz").write_bytes(b"x")
        (self.backups / "my-notes.tar.gz").write_bytes(b"keep")
        runpod_state.prune(self.backups, keep=2)
        self.assertEqual(sorted(path.name for path in self.backups.iterdir()),
                         ["ai-tutor-state-20260102T000000Z.tar.gz", "ai-tutor-state-20260103T000000Z.tar.gz", "my-notes.tar.gz"])

    def test_backup_refuses_state_without_a_database(self):
        empty = self.tmp / "empty"
        (empty / "data").mkdir(parents=True)
        with self.assertRaisesRegex(RuntimeError, "no SQLite database"):
            runpod_state.backup(empty, self.backups, keep=5)
        self.assertEqual(runpod_state.list_archives(self.backups), [])

    def test_verify_ignores_set_aside_copies_but_catches_live_corruption(self):
        (self.state / "pre-restore-20260101T000000Z" / "data").mkdir(parents=True)
        (self.state / "pre-restore-20260101T000000Z" / "data" / "conversations.db").write_bytes(b"SQLite format 3\x00" + b"\x00" * 50)
        self.assertEqual(runpod_state.verify(self.state), [])
        (self.state / "vectorstore" / "chroma.sqlite3").write_bytes(b"SQLite format 3\x00" + b"\x00" * 50)
        self.assertTrue(any("vectorstore/" in problem for problem in runpod_state.verify(self.state)))

    def test_user_count_treats_a_brand_new_database_as_empty(self):
        self.assertEqual(runpod_state.user_count(self.tmp / "missing.db"), 0)
        self.assertEqual(runpod_state.user_count(self.state / "data" / "conversations.db"), 0)   # no users table
        database = self.tmp / "app.db"
        with sqlite3.connect(database) as connection:
            connection.execute("CREATE TABLE users (id TEXT PRIMARY KEY, email TEXT)")
            # The app's own schema setup always adds this placeholder; a first-boot database is still empty.
            connection.execute("INSERT INTO users VALUES ('legacy', 'legacy-local@invalid.local')")
        connection.close()
        self.assertEqual(runpod_state.user_count(database), 0)
        with sqlite3.connect(database) as connection:
            connection.execute("INSERT INTO users VALUES ('u1', 'learner@example.com')")
        connection.close()
        self.assertEqual(runpod_state.user_count(database), 1)

    def test_user_count_on_a_database_created_by_the_app(self):
        """Regression: the real auth schema setup must not make a fresh volume look already in use."""
        database = self.tmp / "fresh" / "conversations.db"
        code = ("import sys; sys.path.insert(0, sys.argv[1]);"
                "from backend.auth_store import initialize_auth_store; initialize_auth_store()")
        env = {key: value for key, value in os.environ.items() if not key.startswith(("AI_TUTOR_", "DATABASE_URL"))}
        env.update(AI_TUTOR_DATA_DIR=str(database.parent), AI_TUTOR_DATABASE_PATH=str(database), AI_TUTOR_ALLOW_SQLITE="1")
        database.parent.mkdir(parents=True)
        result = subprocess.run([sys.executable, "-c", code, str(ROOT)], cwd=ROOT, env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(database.exists())
        self.assertEqual(runpod_state.user_count(database), 0)

    def test_restore_from_kaggle_reuses_the_kaggle_snapshot_check(self):
        def fake_restore(slug, destination):
            make_sqlite(destination / "data" / "conversations.db", rows=7)
            return True
        with mock.patch.object(runpod_state.kaggle_persist, "restore_dataset", side_effect=fake_restore) as restore:
            runpod_state.restore(self.state, None, "owner/state", self.port)
        restore.assert_called_once()
        self.assertEqual(row_count(self.state / "data" / "conversations.db"), 7)


class RequestPathCheckTests(unittest.TestCase):
    def test_classify_names_the_proxy_that_cut_the_request(self):
        self.assertEqual(request_path_check.classify(200), "ok")
        self.assertEqual(request_path_check.classify(524), "cloudflare-timeout-524")
        self.assertEqual(request_path_check.classify(504), "nginx-gateway-timeout-504")
        self.assertIn("no-response", request_path_check.classify(None, "timed out"))

    def test_request_returns_the_session_cookie_even_when_secure(self):
        def opener(request, timeout):
            return FakeResponse(b'{"id": "u1"}', cookies=["ai_tutor_session=abc; HttpOnly; Secure; Path=/"])
        status, payload, cookie, _ = request_path_check.request("http://127.0.0.1:7860/api/auth/login", "POST",
                                                                 {"email": "a@b.c"}, opener=opener)
        self.assertEqual((status, payload, cookie), (200, {"id": "u1"}, "ai_tutor_session=abc"))

    def test_results_are_appended_with_one_header(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        row = {"check": "health", "hop": "nginx", "outcome": "ok"}
        request_path_check.append_rows(tmp, [row])
        request_path_check.append_rows(tmp, [row])
        lines = (tmp / "request_path.csv").read_text().splitlines()
        self.assertEqual(len(lines), 3)
        self.assertTrue(lines[0].startswith("timestamp_utc,check,hop"))

    def test_quiz_check_needs_test_credentials(self):
        with mock.patch.dict(os.environ, {"AI_TUTOR_TEST_EMAIL": "", "AI_TUTOR_TEST_PASSWORD": ""}), \
             mock.patch("builtins.print"):
            self.assertEqual(request_path_check.main(["quiz", "--base-url", "http://127.0.0.1:7860", "--document-id", "d"]), 2)


if __name__ == "__main__":
    unittest.main()
