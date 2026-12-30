"""The test run never reads the developer's git-ignored .env.local (see tests/conftest.py).

A local model setup there (for example OLLAMA_GENERATION_MODELS=qwen-2.5-3b) once broke the model
registry tests and the collection of test_quiz_model_benchmark.py. Real environment variables still
apply; only that one file is skipped, and any other dotenv file still loads normally.
"""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import dotenv

import config
from conftest import ENV_LOCAL_PATH

DEFAULT_CHAT_MODEL = "hf.co/bartowski/Qwen2.5-7B-Instruct-GGUF:Q4_K_M"


class EnvLocalIsolationTests(unittest.TestCase):
    def test_the_skipped_file_is_the_repositorys_env_local(self):
        self.assertEqual(ENV_LOCAL_PATH, (Path(config.BASE_DIR) / ".env.local").resolve())

    def test_loading_env_local_is_a_no_op_during_tests(self):
        key = "AI_TUTOR_ISOLATION_PROBE"
        with tempfile.TemporaryDirectory() as directory:   # a stand-in, so the real .env.local is never read
            fake_env_local = Path(directory) / ".env.local"
            fake_env_local.write_text(f"{key}=from-a-file\n", encoding="utf-8")
            with patch("conftest.ENV_LOCAL_PATH", fake_env_local.resolve()), patch.dict(os.environ):
                os.environ.pop(key, None)
                self.assertFalse(dotenv.load_dotenv(fake_env_local, override=False))
                self.assertNotIn(key, os.environ)

    def test_any_other_dotenv_file_still_loads(self):
        key = "AI_TUTOR_ISOLATION_PROBE"
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ):
            os.environ.pop(key, None)
            other = Path(directory) / "other.env"
            other.write_text(f"{key}=loaded\n", encoding="utf-8")
            self.assertTrue(dotenv.load_dotenv(other, override=False))
            self.assertEqual(os.environ[key], "loaded")

    def test_model_settings_come_from_the_real_environment_or_the_committed_defaults(self):
        self.assertEqual(config.CHAT_MODEL, os.environ.get("OLLAMA_CHAT_MODEL", DEFAULT_CHAT_MODEL))
        self.assertEqual(config.DEFAULT_GENERATION_MODEL, os.environ.get("OLLAMA_DEFAULT_GENERATION_MODEL", "qwen-2.5-7b"))
        if "OLLAMA_GENERATION_MODELS" not in os.environ and config.LLM_BACKEND != "vllm":
            self.assertEqual(config.GENERATION_MODELS, ("qwen-2.5-7b", "gemma3-12b", "llama3.1-8b", "mistral-7b", "phi3.5-mini"))


class LiveDataIsolationTests(unittest.TestCase):
    def test_paths_and_databases_already_in_the_environment_are_never_used(self):
        """A runtime whose environment points at live data (Colab, a configured shell) must not leak into tests."""
        with tempfile.TemporaryDirectory() as directory:
            live = Path(directory).resolve()
            environment = {
                **os.environ, "PYTHONPATH": str(config.BASE_DIR), "PYTHONDONTWRITEBYTECODE": "1",
                "AI_TUTOR_DATA_DIR": str(live / "data"), "AI_TUTOR_DATABASE_PATH": str(live / "data" / "conversations.db"),
                "AI_TUTOR_VECTORSTORE_DIR": str(live / "vectorstore"),
                "AI_TUTOR_INDEXED_FILES_PATH": str(live / "indexed_files.json"),
                "DATABASE_URL": "postgresql://u:p@live.example/db", "SUPABASE_URL": "https://live.example",
                "SUPABASE_SERVICE_ROLE_KEY": "live",
            }
            script = ("import conftest, config, os; from backend import db, auth_store; auth_store.initialize_auth_store(); "
                      "print(db.selected_backend()); print(os.environ.get('SUPABASE_URL'), os.environ.get('SUPABASE_SERVICE_ROLE_KEY')); "
                      "print(*(config.DATA_DIR, config.DATABASE_PATH, config.VECTORSTORE_DIR, config.INDEXED_FILES_PATH), sep='\\n')")
            result = subprocess.run([sys.executable, "-c", script], cwd=Path(config.BASE_DIR) / "tests", env=environment,
                                    capture_output=True, text=True, check=True)
            backend, supabase, *paths = result.stdout.strip().splitlines()[-6:]   # after the app's own log lines
            self.assertEqual((backend, supabase), ("sqlite", "None None"))
            self.assertEqual(len(paths), 4)
            for path in paths:
                self.assertNotIn(live, Path(path).resolve().parents)
            self.assertEqual(list(live.iterdir()), [])   # nothing was created next to the "live" data


if __name__ == "__main__":
    unittest.main()
