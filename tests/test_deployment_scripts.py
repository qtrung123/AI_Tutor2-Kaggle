"""Shared deployment scripts used by the Colab notebook: portable start_colab.sh paths, its
Chroma guard, and the request-path check used for the Chapter 5 measurements.
Nothing here needs a GPU, Ollama or network access."""
import io
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from deployment import request_path_check  # noqa: E402

STARTUP = (ROOT / "deployment" / "start_colab.sh").read_text(encoding="utf-8")
BASH = shutil.which("bash")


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


class StartupPathTests(unittest.TestCase):
    def test_kaggle_working_paths_are_only_overridable_defaults(self):
        for line in STARTUP.splitlines():
            if "/kaggle/working" in line and not line.lstrip().startswith("#"):
                self.assertRegex(line, r'\$\{[A-Z_]+:-/kaggle/working[^}]*\}', line)
        self.assertIn('NGINX_CONF="${AI_TUTOR_NGINX_CONF:-$PROJECT_ROOT/deployment/nginx.conf}"', STARTUP)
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
    """prepare_chroma with a configurable managed root (Kaggle default: /kaggle/working)."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        helpers = STARTUP[STARTUP.index("log() {"):STARTUP.index('stage_started="$(now)"')]
        guard = STARTUP[STARTUP.index("prepare_chroma() {"):STARTUP.index("# Ollama's own breakdown")]
        (self.tmp / "harness.sh").write_text("\n".join(["set -Eeuo pipefail", helpers, guard, "prepare_chroma",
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


@unittest.skipUnless(BASH, "bash is required")
class StartupScriptParsesTests(unittest.TestCase):
    def test_startup_scripts_parse(self):
        for name in ("start_colab.sh", "start_kaggle.sh", "start_vllm.sh"):
            with self.subTest(script=name):
                result = subprocess.run([BASH, "-n", posix(ROOT / "deployment" / name)], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)


@unittest.skipUnless(BASH, "bash is required")
class OldNotebookCompatibilityTests(unittest.TestCase):
    """Copies of the notebook saved before the rename run `bash <project>/deployment/start_kaggle.sh`."""

    def run_old_name(self, startup_body, *args, **env):
        """The real start_kaggle.sh next to a stand-in for start_colab.sh, called as those notebooks do."""
        project = Path(tempfile.mkdtemp()) / "project with space"
        self.addCleanup(shutil.rmtree, project.parent, ignore_errors=True)
        (project / "deployment").mkdir(parents=True)
        shutil.copy(ROOT / "deployment" / "start_kaggle.sh", project / "deployment")
        (project / "deployment" / "start_colab.sh").write_text(startup_body, encoding="utf-8", newline="\n")
        return subprocess.run([BASH, posix(project / "deployment" / "start_kaggle.sh"), *args], cwd=project,
                              capture_output=True, text=True, timeout=60, env={**os.environ, **env})

    def test_arguments_environment_output_and_directory_pass_through(self):
        result = self.run_old_name('printf "[%s]" "$@"; echo; echo "$OLLAMA_CHAT_MODEL"; basename "$PWD"; echo problem >&2\n',
                                   "one", "two words", "", OLLAMA_CHAT_MODEL="hf.co/some/model:Q4")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines(), ["[one][two words][]", "hf.co/some/model:Q4", "project with space"])
        self.assertEqual(result.stderr.strip(), "problem")

    def test_exit_codes_pass_through(self):
        for code in (0, 1, 37):
            with self.subTest(code=code):
                self.assertEqual(self.run_old_name(f"exit {code}\n").returncode, code)

    def test_it_only_forwards_and_replaces_its_own_process(self):
        """exec: stopping the process the notebook started stops the real script, not a wrapper around it."""
        lines = (ROOT / "deployment" / "start_kaggle.sh").read_text(encoding="utf-8").splitlines()
        code = [line for line in lines if line and not line.startswith("#")]
        self.assertEqual(code, ['exec bash "$(dirname "${BASH_SOURCE[0]}")/start_colab.sh" "$@"'])

    def test_the_output_older_notebooks_parse_is_still_printed(self):
        """Their services cell splits the startup time with these lines of the script."""
        for marker in ("Chroma embedding marker", "Initialized Chroma", "WARNING: Embedding model",
                       "Incrementally indexing", "Starting FastAPI", 'log_timing "wait for chat warmup"',
                       'printf "[timing] %s: %.1fs\\n"'):
            self.assertIn(marker, STARTUP)

    def test_the_nginx_config_the_startup_script_uses_exists(self):
        self.assertTrue((ROOT / "deployment" / "nginx.conf").is_file())
        self.assertFalse((ROOT / "deployment" / "nginx.kaggle.conf").exists())


class FakeResponse(io.BytesIO):
    def __init__(self, body: bytes, status: int = 200, cookies=()):
        super().__init__(body)
        self.status = status
        self.headers = mock.Mock(get_all=lambda name: list(cookies))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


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
