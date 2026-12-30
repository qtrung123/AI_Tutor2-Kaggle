"""Colab launcher (AI_Tutor_Colab_Demo (1).ipynb): the Google Drive restore overlapping the dependency
installs, and the Cloudflare gateway check (User-Agent and this deployment's instance id).

The real cell sources are executed with faked Drive, processes, HTTP and clock, as in
tests/test_startup_perf.py."""

import io
import json
import os
import shutil
import sqlite3
import sys
import tempfile
import threading
import time
import types
import unittest
import urllib.error
import urllib.request
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).parents[1]
NOTEBOOK_PATH = ROOT / "AI_Tutor_Colab_Demo (1).ipynb"
QWEN = "hf.co/bartowski/Qwen2.5-7B-Instruct-GGUF:Q4_K_M"


def cell(cell_id: str) -> str:
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    [match] = [c for c in notebook["cells"] if c.get("id") == cell_id]
    return "".join(match["source"])


STATE_CELL, SERVICES_CELL, EARLY_TUNNEL_CELL, CLOUDFLARE_CELL, TIMING_CELL, TESTS_CELL = (
    "57fe69ec", "b57020be", "3f1c2a7e", "57b57f91", "168f3c96", "9076d7d3")


@contextmanager
def capture():
    out = io.StringIO()
    with redirect_stdout(out):
        yield out


def write_database(path, value):
    connection = sqlite3.connect(path)
    connection.execute("CREATE TABLE state (value TEXT)")
    connection.execute("INSERT INTO state VALUES (?)", (value,))
    connection.commit()
    connection.close()


def read_database(path):
    connection = sqlite3.connect(path)
    try:
        return connection.execute("SELECT value FROM state").fetchone()[0]
    finally:
        connection.close()


def timed_namespace(**extra):
    timings = {}

    @contextmanager
    def timed(stage):
        started = time.time()
        try:
            yield
        finally:
            timings[stage] = time.time() - started

    return {"timed": timed, "STARTUP_TIMINGS": timings, **extra}


@unittest.skipUnless(NOTEBOOK_PATH.exists(), "Colab notebook not present")
class DriveRestoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.project = self.tmp / "project"
        self.project.mkdir()
        self.drive = self.tmp / "drive" / "backup"
        for name, filename in (("data", "conversations.db"), ("vectorstore", "chroma.sqlite3")):
            (self.drive / name).mkdir(parents=True)
            write_database(self.drive / name / filename, f"saved {name}")
        google = types.ModuleType("google")
        colab = types.ModuleType("google.colab")
        colab.drive = types.SimpleNamespace(mount=lambda path: None)
        google.colab = colab
        modules = patch.dict(sys.modules, {"google": google, "google.colab": colab})
        modules.start()
        self.addCleanup(modules.stop)
        env = patch.dict(os.environ, {})
        env.start()
        self.addCleanup(env.stop)
        self.source = cell(STATE_CELL).replace("/kaggle/working", self.tmp.as_posix())
        self.namespace = timed_namespace(ENABLE_DRIVE_BACKUP=True, DRIVE_BACKUP_DIR=str(self.drive),
                                         PROJECT_ROOT=str(self.project), RESTORE_SNAPSHOT="auto")

    def run_state_cell(self):
        with capture() as out:
            exec(compile(self.source, "state-cell", "exec"), self.namespace)
        return out.getvalue()

    def test_the_copy_runs_in_the_background_and_is_awaited_before_the_services(self):
        release = threading.Event()
        real_copytree = shutil.copytree

        def slow_copytree(*args, **kwargs):
            release.wait(10)
            return real_copytree(*args, **kwargs)

        with patch("shutil.copytree", side_effect=slow_copytree):
            out = self.run_state_cell()
            # The cell returned while the copy is still running: the dependencies cell can run now.
            thread = self.namespace["STATE_RESTORE"]["thread"]
            self.assertTrue(thread.is_alive())
            self.assertIn("in the background", out)
            # A backup now would replace the Drive copy with a partial one: refused.
            with capture() as backup_out:
                self.assertFalse(self.namespace["save_state_snapshot"]("test"))
            self.assertIn("restore is still running", backup_out.getvalue())
            release.set()
            with capture() as wait_out:
                self.namespace["wait_for_state_restore"]()
        self.assertFalse(thread.is_alive())
        self.assertEqual(read_database(self.project / "data" / "conversations.db"), "saved data")
        self.assertEqual(read_database(self.project / "vectorstore" / "chroma.sqlite3"), "saved vectorstore")
        self.assertIn("Restored from Google Drive: data", wait_out.getvalue())
        timings = self.namespace["STARTUP_TIMINGS"]
        for stage in ("state restore", "state restore wait", "state restore > Drive copy (background)"):
            self.assertIn(stage, timings)

    def test_newer_local_files_are_never_overwritten(self):
        (self.project / "data").mkdir()
        write_database(self.project / "data" / "conversations.db", "newer local")
        self.run_state_cell()
        with capture() as out:
            self.namespace["wait_for_state_restore"]()
        self.assertEqual(read_database(self.project / "data" / "conversations.db"), "newer local")
        self.assertIn("Kept existing runtime files instead of overwriting: data", out.getvalue())

    def partial_copytree(self, failing_name):
        """copytree that copies everything except `failing_name`, where it writes one file and fails."""
        real_copytree = shutil.copytree

        def copytree(source, destination, **kwargs):
            if Path(destination).name == failing_name:
                Path(destination).mkdir(parents=True, exist_ok=True)
                (Path(destination) / "half-written.bin").write_text("partial")
                raise OSError("Drive read failed")
            return real_copytree(source, destination, **kwargs)

        return copytree

    def test_a_failed_copy_stops_the_services_leaves_nothing_partial_and_a_rerun_retries(self):
        with patch("shutil.copytree", side_effect=self.partial_copytree("vectorstore")):
            self.run_state_cell()
            with capture(), self.assertRaisesRegex(RuntimeError, "Drive read failed.*rerun the state cell"):
                self.namespace["wait_for_state_restore"]()
        # A snapshot appears in the project as a whole: not even the folder that copied fine is there yet.
        self.assertEqual(list(self.project.iterdir()), [])
        with capture():
            self.assertFalse(self.namespace["save_state_snapshot"]("test"))    # never back up a failed restore
        self.run_state_cell()
        with capture():
            self.namespace["wait_for_state_restore"]()
        self.assertEqual(read_database(self.project / "data" / "conversations.db"), "saved data")
        self.assertEqual(read_database(self.project / "vectorstore" / "chroma.sqlite3"), "saved vectorstore")
        self.assertIsNone(self.namespace["STATE_RESTORE"]["error"])

    def test_a_partial_copy_that_cannot_be_removed_never_reaches_the_project(self):
        with patch("shutil.copytree", side_effect=self.partial_copytree("data")), \
                patch("shutil.rmtree", side_effect=lambda path, ignore_errors=False: None):
            self.run_state_cell()
            with capture(), self.assertRaisesRegex(RuntimeError, "Drive read failed"):
                self.namespace["wait_for_state_restore"]()
        self.assertTrue((self.tmp / ".persist" / "restore" / "data" / "half-written.bin").exists())
        self.assertEqual(list(self.project.iterdir()), [])
        with capture():
            self.assertFalse(self.namespace["save_state_snapshot"]("test"))
        with self.assertRaises(RuntimeError):                                  # the services stay blocked
            self.namespace["wait_for_state_restore"]()
        self.run_state_cell()                                                  # the retry starts from a clean copy
        with capture():
            self.namespace["wait_for_state_restore"]()
        self.assertEqual([path.name for path in (self.project / "data").iterdir()], ["conversations.db"])
        self.assertEqual(read_database(self.project / "data" / "conversations.db"), "saved data")

    def test_without_drive_backup_nothing_is_restored_and_the_wait_is_free(self):
        self.namespace["ENABLE_DRIVE_BACKUP"] = False
        self.run_state_cell()
        self.namespace["wait_for_state_restore"]()
        self.assertFalse((self.project / "data").exists())
        self.assertEqual(self.namespace["STARTUP_TIMINGS"]["state restore wait"] < 1, True)


@unittest.skipUnless(NOTEBOOK_PATH.exists(), "Colab notebook not present")
class ServicesCellOrderTests(unittest.TestCase):
    def test_the_restore_is_awaited_before_any_service_or_lecture_copy(self):
        source = cell(SERVICES_CELL)
        wait = source.index("wait_for_state_restore()")
        for later in ("data_dir.mkdir", "LECTURE_INPUT_DIR:", "deployment/start_kaggle.sh"):
            self.assertLess(wait, source.index(later))

    def test_the_timing_table_includes_the_restore_wait(self):
        self.assertIn('"dependencies", "state restore wait", "ollama/models"', cell(TIMING_CELL))

    def test_the_warmup_repeat_probe_is_off_by_default_and_passed_to_the_script(self):
        config = cell("9f872e66")
        self.assertIn("WARMUP_REPEAT_PROBE = False", config)
        self.assertIn('"AI_TUTOR_WARMUP_REPEAT_PROBE": int(WARMUP_REPEAT_PROBE)', config)
        startup = (ROOT / "deployment" / "start_kaggle.sh").read_text(encoding="utf-8")
        self.assertIn('AI_TUTOR_WARMUP_REPEAT_PROBE="${AI_TUTOR_WARMUP_REPEAT_PROBE:-0}"', startup)


class FakeClock:
    def __init__(self):
        self.now = 1_000_000.0
        self.lock = threading.Lock()

    def time(self):
        with self.lock:
            return self.now

    def sleep(self, seconds):
        with self.lock:
            self.now += seconds


class FakeResponse(io.BytesIO):
    def __init__(self, status, body, headers=None):
        super().__init__(body.encode())
        self.status = status
        self.headers = headers or {}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@unittest.skipUnless(NOTEBOOK_PATH.exists(), "Colab notebook not present")
class GatewayCheckTests(unittest.TestCase):
    TUNNEL = "https://quiet-river-1234.trycloudflare.com"
    GATEWAY = "https://ai-tutor-gateway.quoctrung121212.workers.dev"
    HEALTH = {"status": "ok", "chat_model": QWEN, "embedding_model": "bge-m3"}

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        (self.tmp / "cloudflared").write_text("binary")
        (self.tmp / "runtime").mkdir()
        self.paths = {
            '"/kaggle/working/ai-tutor-runtime"': repr((self.tmp / "runtime").as_posix()),
            '"/kaggle/working/ai-tutor-logs/cloudflared.log"': repr((self.tmp / "logs" / "cloudflared.log").as_posix()),
            '"/usr/local/bin/cloudflared"': repr((self.tmp / "cloudflared").as_posix()),
        }
        self.instance = "new-instance"
        (self.tmp / "runtime" / "instance-id").write_text(f"{self.instance}\n")
        self.clock = FakeClock()
        self.requests = []
        self.put_at = None
        # The gateway serves the older (still healthy) deployment until KV propagates this many seconds
        # after the write; None: it never does within the test.
        self.propagation_seconds = 20
        self.gateway_instance_before_write = "old-instance"
        self.kv_write_status = 200
        self.tunnel_log = f"INF |  {self.TUNNEL}  |\nINF Registered tunnel connection connIndex=0\n"
        self.tunnel_exit_code = None
        patches = [
            patch.dict(os.environ, {"CLOUDFLARE_API_TOKEN": "token", "CLOUDFLARE_ACCOUNT_ID": "account",
                                    "CLOUDFLARE_KV_NAMESPACE_ID": "namespace"}),
            patch("urllib.request.urlopen", side_effect=self.urlopen),
            patch("subprocess.Popen", side_effect=self.popen),
            patch("shutil.which", return_value=None),
            patch("time.time", side_effect=self.clock.time),
            patch("time.sleep", side_effect=self.clock.sleep),
        ]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)

    def popen(self, command, stdout, **kwargs):
        stdout.write(self.tunnel_log)
        stdout.flush()
        return types.SimpleNamespace(pid=4242, returncode=self.tunnel_exit_code, poll=lambda: self.tunnel_exit_code)

    def gateway_instance(self):
        if self.put_at is not None and self.propagation_seconds is not None \
                and self.clock.time() >= self.put_at + self.propagation_seconds:
            return self.instance
        return self.gateway_instance_before_write

    def urlopen(self, request, timeout=None):
        if request.get_method() == "PUT":
            self.requests.append(("PUT", request.data.decode(), self.clock.time()))
            if self.kv_write_status != 200:
                return FakeResponse(self.kv_write_status, '{"success": false}')
            self.put_at = self.clock.time()
            return FakeResponse(200, '{"success": true}')
        url = request.full_url
        agent = request.get_header("User-agent") or "Python-urllib/3.13"
        self.requests.append(("GET", url, self.clock.time(), agent))
        if url.startswith(self.GATEWAY):
            if agent.startswith("Python-urllib"):   # Cloudflare error 1010
                raise urllib.error.HTTPError(url, 403, "Forbidden", {}, io.BytesIO(b"error code: 1010"))
            return FakeResponse(200, json.dumps(self.HEALTH), {"X-AI-Tutor-Instance": self.gateway_instance()})
        return FakeResponse(200, json.dumps(self.HEALTH), {"X-AI-Tutor-Instance": self.instance})

    def source(self, cell_id):
        text = cell(cell_id)
        for old, new in self.paths.items():
            text = text.replace(old, new)
        return text

    def run_cells(self, services_seconds=150, namespace=None):
        namespace = namespace or timed_namespace(PUBLIC_PORT=7860, OLLAMA_CHAT_MODEL=QWEN,
                                                 OLLAMA_EMBEDDING_MODEL="bge-m3", EARLY_GATEWAY_UPDATE=False)
        with capture() as out:
            exec(compile(self.source(EARLY_TUNNEL_CELL), "early-tunnel-cell", "exec"), namespace)
            namespace["TUNNEL_THREAD"].join(timeout=10)
            self.clock.sleep(services_seconds)
            try:
                exec(compile(self.source(CLOUDFLARE_CELL), "cloudflare-cell", "exec"), namespace)
            finally:
                self.output = out.getvalue()
        return namespace

    def puts(self):
        return [r for r in self.requests if r[0] == "PUT"]

    def test_ready_as_soon_as_the_gateway_serves_this_deployment_not_after_a_fixed_minute(self):
        namespace = self.run_cells()
        [(_, origin, written_at)] = self.puts()
        self.assertEqual(origin, self.TUNNEL)
        public_health = next(r[2] for r in self.requests if r[0] == "GET" and r[1].startswith(self.TUNNEL))
        self.assertGreaterEqual(written_at, public_health)   # still written only after the public check
        self.assertTrue(namespace["GATEWAY_READY"])
        self.assertIn("Permanent AI Tutor URL (verified)", self.output)
        waited = namespace["STARTUP_TIMINGS"]["cloudflare gateway"]
        self.assertGreaterEqual(waited, 20)    # the older deployment was never taken for this one
        self.assertLess(waited, 30)            # but no fixed 60 s wait either

    def test_a_tunnel_that_exits_fails_the_cloudflare_cell(self):
        self.tunnel_log = "ERR failed to request quick Tunnel\n"
        self.tunnel_exit_code = 1
        with self.assertRaisesRegex(RuntimeError, "Cloudflare tunnel failed to start"):
            self.run_cells()
        self.assertEqual(self.puts(), [])

    def test_a_rejected_kv_write_is_never_reported_as_a_ready_gateway(self):
        self.kv_write_status = 500
        namespace = self.run_cells()
        self.assertEqual([origin for _, origin, _ in self.puts()], [self.TUNNEL])
        self.assertFalse(namespace["GATEWAY_UPDATED"])
        self.assertFalse(namespace["GATEWAY_READY"])
        self.assertEqual(namespace["PUBLIC_URL"], self.TUNNEL)     # the app stays reachable through the tunnel
        self.assertNotIn("Permanent AI Tutor URL (verified)", self.output)

    def test_every_check_sends_a_user_agent_cloudflare_accepts(self):
        self.run_cells()
        agents = {r[3] for r in self.requests if r[0] == "GET"}
        self.assertEqual(agents, {"ai-tutor-colab-launcher"})

    def test_an_older_healthy_deployment_is_never_reported_as_this_one(self):
        self.propagation_seconds = None
        namespace = self.run_cells()
        self.assertTrue(namespace["GATEWAY_UPDATED"])
        self.assertFalse(namespace["GATEWAY_READY"])
        self.assertIn("NOT verified yet", self.output)
        self.assertIn("still serving another deployment", self.output)

    def test_a_gateway_already_serving_this_deployment_is_left_unchanged(self):
        self.gateway_instance_before_write = self.instance   # e.g. a rerun that reused services and tunnel
        namespace = self.run_cells()
        self.assertEqual(self.puts(), [])
        self.assertTrue(namespace["GATEWAY_READY"])
        self.assertLess(namespace["STARTUP_TIMINGS"]["cloudflare gateway"], 1)
        self.assertIn("left unchanged", self.output)

    def test_without_an_instance_id_the_existing_deployment_keeps_the_gateway(self):
        # The gateway answers healthy (the older deployment); nothing proves this runtime is verified.
        (self.tmp / "runtime" / "instance-id").unlink()
        namespace = self.run_cells()
        self.assertEqual(self.puts(), [])                     # KV untouched
        self.assertFalse(namespace["GATEWAY_UPDATED"])
        self.assertFalse(namespace["GATEWAY_READY"])
        self.assertIn("nginx did not send X-AI-Tutor-Instance", self.output)
        self.assertIn("Permanent gateway NOT updated", self.output)
        self.assertNotIn("Permanent AI Tutor URL (verified)", self.output)
        self.assertLess(namespace["STARTUP_TIMINGS"]["cloudflare gateway"], 1)

    def test_early_gateway_update_is_ignored_so_kv_is_only_written_after_verification(self):
        namespace = timed_namespace(PUBLIC_PORT=7860, OLLAMA_CHAT_MODEL=QWEN,
                                    OLLAMA_EMBEDDING_MODEL="bge-m3", EARLY_GATEWAY_UPDATE=True)
        namespace = self.run_cells(namespace=namespace)
        [(_, origin, written_at)] = self.puts()
        public_health = next(r[2] for r in self.requests if r[0] == "GET" and r[1].startswith(self.TUNNEL))
        self.assertGreaterEqual(written_at, public_health)    # never from the tunnel thread, before the services
        self.assertIn("EARLY_GATEWAY_UPDATE is ignored on Colab", self.output)
        self.assertTrue(namespace["GATEWAY_READY"])

    def test_a_tunnel_reaching_another_nginx_never_gets_the_gateway(self):
        original = self.urlopen

        def urlopen(request, timeout=None):
            if request.get_method() == "GET" and request.full_url.startswith(self.TUNNEL):
                self.requests.append(("GET", request.full_url, self.clock.time(), request.get_header("User-agent")))
                return FakeResponse(200, json.dumps(self.HEALTH), {"X-AI-Tutor-Instance": "someone-else"})
            return original(request, timeout)

        with patch("urllib.request.urlopen", side_effect=urlopen):
            namespace = self.run_cells()
        self.assertEqual(self.puts(), [])
        self.assertFalse(namespace["GATEWAY_READY"])
        self.assertIn("another instance id", self.output)
        self.assertIn("the existing deployment keeps the gateway", self.output)


class TestsCellTests(unittest.TestCase):
    """The optional tests cell: pytest (so tests/conftest.py isolates the data paths), without the launcher's
    settings, secrets or database."""

    def run_cell(self, quick_start):
        environment = {"PATH": "/usr/bin", "HOME": "/root", "LLM_BACKEND": "ollama", "OLLAMA_MODELS": "/cache",
                       "OLLAMA_GENERATION_MODELS": "qwen-2.5-7b", "AI_TUTOR_DATABASE_PATH": "/live/data/conversations.db",
                       "AI_TUTOR_ALLOW_SQLITE": "1", "DATABASE_URL": "postgresql://live", "SUPABASE_URL": "https://live",
                       "GOOGLE_CLIENT_SECRET": "secret"}
        namespace = {"QUICK_START": quick_start, "PROJECT_ROOT": "/kaggle/working/AI_Tutor2",
                     "APP_ENV": {"LLM_BACKEND": "ollama", "OLLAMA_GENERATION_MODELS": "qwen-2.5-7b"},
                     "SECRET_KEYS": ["GOOGLE_CLIENT_SECRET"]}
        with patch.dict("os.environ", environment, clear=True), patch("subprocess.run") as run, capture():
            exec(compile(cell(TESTS_CELL), "tests-cell", "exec"), namespace)
        return run.call_args_list

    def test_runs_pytest_without_the_live_settings_or_secrets(self):
        [call] = self.run_cell(quick_start=False)
        self.assertEqual(call.args[0][1:4], ["-m", "pytest", "tests"])
        self.assertEqual(call.kwargs["cwd"], "/kaggle/working/AI_Tutor2")
        self.assertTrue(call.kwargs["check"])
        self.assertEqual(call.kwargs["env"], {"PATH": "/usr/bin", "HOME": "/root"})

    def test_normal_run_all_skips_the_tests(self):
        self.assertEqual(self.run_cell(quick_start=True), [])


if __name__ == "__main__":
    unittest.main()
