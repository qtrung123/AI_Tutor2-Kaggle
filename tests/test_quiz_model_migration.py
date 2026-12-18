"""Phase 2 of model-isolated learning: the quizzes.model_id migration, flashcard-set provenance, the
quiz-scoped explanation cache key, and the backup-first, dry-run-by-default legacy cleanup.

Real SQLite file per test. The pre-migration database is recreated by dropping the Phase 2 columns
(SQLite >= 3.35) and the backfill marker from a current one."""

import json
import os
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from backend import (
    auth_store, db, flashcard_store, indexed_document_store, legacy_model_cleanup, quiz_attempt_service, quiz_store,
    study_planner_store,
)
from backend.flashcard_service import FLASHCARD_VERSION

DOC, OTHER_DOC = "notes.pdf", "other.pdf"
QWEN, GEMMA = "qwen-2.5-7b", "gemma3-12b"


def question(index: int, explanation: str = "") -> dict:
    return {"id": index, "question": f"Question {index}?", "options": ["A. a", "B. b", "C. c", "D. d"],
            "correct_answer": "A", "question_type": "single_choice", "topic_id": "document", "difficulty": "easy",
            "explanation": explanation, "source_chunk_ids": []}


class _Raw:
    def __init__(self, path):
        self.connection = sqlite3.connect(path)

    def __enter__(self):
        return self.connection

    def __exit__(self, exc_type, *_):
        try:
            if exc_type is None:
                self.connection.commit()
        finally:
            self.connection.close()


class MigrationTestCase(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.db_path = self.root / "app.db"
        self.patches = [patch.object(module, "DATABASE_PATH", self.db_path) for module in (
            auth_store, quiz_store, flashcard_store, study_planner_store, indexed_document_store)]
        self.patches += [
            patch.object(indexed_document_store, "INDEXED_FILES_PATH", self.root / "indexed_files.json"),
            patch.object(quiz_store, "LEGACY_GENERATED_QUIZZES_PATH", self.root / "missing_quizzes.json"),
            patch.object(quiz_store, "LEGACY_QUIZ_ATTEMPTS_PATH", self.root / "missing_attempts.json"),
            patch.object(quiz_store, "LEGACY_QUIZ_EXPLANATIONS_PATH", self.root / "missing_explanations.json"),
        ]
        for item in self.patches:
            item.start()
        self.owner = auth_store.create_user("Learner", "migration@example.com", "long-password-123")["id"]
        quiz_store.initialize_quiz_store()
        flashcard_store.initialize_flashcard_store()
        study_planner_store.initialize_study_planner_store()

    def tearDown(self):
        db.close_pools()
        for item in reversed(self.patches):
            item.stop()
        self.temp.cleanup()

    # ---- helpers ---------------------------------------------------------------------------------
    def connect(self):
        """A raw connection that is committed and CLOSED on exit (Windows locks open SQLite files)."""
        return _Raw(self.db_path)

    def sql(self, statement: str, params=()) -> list:
        with self.connect() as connection:
            connection.row_factory = sqlite3.Row
            return connection.execute(statement, params).fetchall()

    def insert_row(self, table: str, values: dict) -> None:
        """Insert with every other NOT NULL column without a default filled in (test data only)."""
        with self.connect() as connection:
            for column in connection.execute(f"PRAGMA table_info({table})").fetchall():
                name, kind, notnull, default = column[1], column[2], column[3], column[4]
                if notnull and default is None and name not in values:
                    values[name] = 0 if "INT" in kind.upper() or "REAL" in kind.upper() else ""
            names = list(values)
            connection.execute(f"INSERT INTO {table} ({','.join(names)}) VALUES ({','.join('?' * len(names))})",
                               [values[name] for name in names])

    def flashcard_set(self, model_id: str, document_id: str = DOC) -> str:
        identity = {"owner_id": self.owner, "document_id": document_id, "document_hash": "h", "flashcard_version": FLASHCARD_VERSION,
                    "model_id": model_id, "runtime_model": "runtime", "flashcard_language": "auto"}
        return flashcard_store.save_flashcards(identity, [{"front": "Front", "back": "Back", "source_chunk_ids": []}])["set_id"]

    def quiz(self, quiz_id: str, plan: dict, generation_model: dict | None = None, document_id: str = DOC,
             benchmark: str | None = None, questions=None) -> str:
        quiz = {"quiz_id": quiz_id, "title": quiz_id, "topic_id": "document", "assessment_scope": "document",
                "assessment_plan": plan, "questions": questions or [question(1), question(2)]}
        if generation_model is not None:   # stored inside the plan, as quiz_service saves it
            quiz["generation_model"] = generation_model
            quiz["assessment_plan"] = {**plan, "generation_model": generation_model}
        if benchmark:
            quiz["benchmark_id"] = benchmark
        quiz_store.save_quiz(document_id, "easy", quiz, self.owner)
        return quiz_id

    def attempt(self, attempt_id: str, quiz_id: str | None, answers: int = 1) -> None:
        self.insert_row("quiz_attempts", {"attempt_id": attempt_id, "quiz_id": quiz_id, "document_id": DOC, "difficulty": "easy",
                                          "started_at": "2026-01-01", "updated_at": "2026-01-01", "student_id": self.owner,
                                          "is_latest": 0})
        for index in range(1, answers + 1):
            self.insert_row("quiz_attempt_answers", {"attempt_id": attempt_id, "question_id": index, "selected_answer": "A",
                                                     "correct_answer": "A", "is_correct": 1})

    def to_pre_phase2(self) -> None:
        """Turn the database back into its pre-Phase-2 shape: no model/provenance columns, no marker."""
        with self.connect() as connection:
            connection.execute("DROP INDEX IF EXISTS idx_quizzes_owner_document_model")
            connection.execute("ALTER TABLE quizzes DROP COLUMN model_id")
            connection.execute("ALTER TABLE quizzes DROP COLUMN flashcard_set_id")
            connection.execute("ALTER TABLE quiz_explanations DROP COLUMN quiz_id")
            connection.execute("DELETE FROM app_metadata WHERE key = ?", (quiz_store.QUIZ_MODEL_BACKFILL_KEY,))

    def columns(self, table: str) -> set[str]:
        return {row["name"] for row in self.sql(f"PRAGMA table_info({table})")}

    def models(self) -> dict:
        return {row["quiz_id"]: (row["model_id"], row["flashcard_set_id"])
                for row in self.sql("SELECT quiz_id, model_id, flashcard_set_id FROM quizzes")}


class QuizModelMigrationTests(MigrationTestCase):
    def legacy_database(self) -> dict:
        qwen_set = self.flashcard_set(QWEN)
        other_doc_set = self.flashcard_set(QWEN, OTHER_DOC)
        gone_set = self.flashcard_set(GEMMA)
        practice = {"planner_version": quiz_store.FLASHCARD_WRITTEN_PLANNER_VERSION, "source": "flashcards"}
        ids = {
            "gemma": self.quiz("gemma", {"planner_version": "study_units"},
                               {"model_id": GEMMA, "name": "gemma3", "quantization": "q4_K_M"}),
            "unknown": self.quiz("unknown", {"planner_version": "legacy"}),
            "practice": self.quiz("practice", {**practice, "flashcard_set_id": qwen_set}),
            "deleted_set": self.quiz("deleted_set", {**practice, "flashcard_set_id": gone_set}),
            "wrong_document": self.quiz("wrong_document", {**practice, "flashcard_set_id": other_doc_set}),
            "named_only": self.quiz("named_only", {"planner_version": "study_units",
                                                   "generation_model": {"name": "Qwen2.5-7B-Instruct", "quantization": "Q4_K_M"}}),
        }
        with self.connect() as connection:
            connection.execute("DELETE FROM flashcards WHERE set_id = ?", (gone_set,))
            connection.execute("DELETE FROM flashcard_sets WHERE set_id = ?", (gone_set,))
        self.to_pre_phase2()
        return {"qwen_set": qwen_set, "other_doc_set": other_doc_set, "gone_set": gone_set, **ids}

    def test_existing_quizzes_are_attributed_only_from_reliable_metadata(self):
        data = self.legacy_database()
        self.assertNotIn("model_id", self.columns("quizzes"))
        quiz_store.initialize_quiz_store()   # what every startup does
        self.assertTrue({"model_id", "flashcard_set_id"} <= self.columns("quizzes"))
        self.assertIn("quiz_id", self.columns("quiz_explanations"))
        self.assertTrue(self.sql("SELECT name FROM sqlite_master WHERE name = 'idx_quizzes_owner_document_model'"))
        self.assertEqual(self.models(), {
            "gemma": (GEMMA, None),                                   # recorded generation model
            "unknown": (None, None),                                  # nothing recorded: never guessed
            "practice": (QWEN, data["qwen_set"]),                     # verified flashcard set of the same document
            "deleted_set": (None, data["gone_set"]),                  # its set no longer exists: unknown
            "wrong_document": (None, data["other_doc_set"]),          # set of another document: not trusted
            "named_only": (None, None),                               # a name alone is not a model id
        })
        marker = json.loads(self.sql("SELECT value FROM app_metadata WHERE key = ?",
                                     (quiz_store.QUIZ_MODEL_BACKFILL_KEY,))[0]["value"])
        self.assertEqual((marker["checked"], marker["attributed"]), (6, 2))

    def test_the_migration_is_idempotent_and_never_deletes(self):
        self.legacy_database()
        quiz_store.initialize_quiz_store()
        before = self.models()
        counts = list(self.sql("SELECT (SELECT COUNT(*) FROM quizzes), (SELECT COUNT(*) FROM quiz_questions)")[0])
        # A later edit (or a fixed row) is never overwritten by a second run.
        with self.connect() as connection:
            connection.execute("UPDATE quizzes SET model_id = 'qwen-2.5-7b' WHERE quiz_id = 'unknown'")
        for _ in range(3):
            quiz_store.initialize_quiz_store()
        self.assertEqual(self.models(), {**before, "unknown": (QWEN, None)})
        self.assertEqual(list(self.sql("SELECT (SELECT COUNT(*) FROM quizzes), (SELECT COUNT(*) FROM quiz_questions)")[0]), counts)
        self.assertEqual(len(self.sql("SELECT * FROM app_metadata WHERE key = ?", (quiz_store.QUIZ_MODEL_BACKFILL_KEY,))), 1)

    def test_a_fresh_database_gets_the_columns_and_marker_with_nothing_to_attribute(self):
        self.assertTrue({"model_id", "flashcard_set_id"} <= self.columns("quizzes"))
        marker = json.loads(self.sql("SELECT value FROM app_metadata WHERE key = ?",
                                     (quiz_store.QUIZ_MODEL_BACKFILL_KEY,))[0]["value"])
        self.assertEqual(marker["checked"], 0)

    def test_new_quizzes_store_their_model_and_flashcard_set(self):
        qwen_set = self.flashcard_set(QWEN)
        self.quiz("new_gemma", {"planner_version": "study_units", "flashcard_set_id": qwen_set},
                  {"model_id": GEMMA, "name": "gemma3", "quantization": "q4_K_M"})
        self.quiz("new_practice", {"planner_version": quiz_store.FLASHCARD_WRITTEN_PLANNER_VERSION, "flashcard_set_id": qwen_set})
        self.quiz("new_unknown", {"planner_version": "study_units"})
        models = self.models()
        self.assertEqual(models["new_gemma"], (GEMMA, qwen_set))   # the generating model, with its card provenance
        self.assertEqual(models["new_practice"], (QWEN, qwen_set))
        self.assertEqual(models["new_unknown"], (None, None))
        loaded = quiz_store.get_quiz_by_id("new_gemma", self.owner)
        self.assertEqual((loaded["model_id"], loaded["flashcard_set_id"]), (GEMMA, qwen_set))

    def test_generated_quizzes_record_the_flashcard_set_they_were_built_from(self):
        from quiz_fixtures import FakeModel, candidates, make_chunks

        from backend import quiz_service

        cards = [{"flashcard_id": f"f{i}", "set_id": "set-qwen", "front": f"Term {i}", "back": f"Meaning {i}",
                  "source_chunk_ids": []} for i in range(3)]
        FakeModel.reset([{"questions": candidates(range(15))}])
        document = {"id": DOC, "title": "Notes", "hash": "h"}
        with patch.object(quiz_service, "_document_lookup", return_value={DOC: document}), \
             patch.object(quiz_service, "get_document_chunks", return_value=make_chunks(12, 2)), \
             patch.object(quiz_service, "ChatOllama", FakeModel), \
             patch.object(quiz_service, "usable_flashcards", return_value=cards), \
             patch.object(quiz_service, "save_quiz_validation_event"):
            quiz = quiz_service.generate_quiz(DOC, "easy", "document", regenerate=True, owner_id=self.owner,
                                              model_id="hf.co/bartowski/Qwen2.5-7B-Instruct-GGUF:Q4_K_M", question_count=12)
        self.assertEqual(quiz["assessment_plan"]["flashcard_set_id"], "set-qwen")
        self.assertEqual(self.models()[quiz["quiz_id"]], (QWEN, "set-qwen"))


class ExplanationKeyTests(MigrationTestCase):
    def test_two_quizzes_in_one_slot_never_share_question_explanations(self):
        self.quiz("quiz-a", {"planner_version": "study_units"}, {"model_id": QWEN})
        self.quiz("quiz-b", {"planner_version": "study_units"}, {"model_id": GEMMA})
        replies = iter([{"explanation": "about quiz A"}, {"explanation": "about quiz B"}])
        with patch.object(quiz_attempt_service, "explain_quiz_answer", side_effect=lambda **_: next(replies)) as llm:
            first = quiz_attempt_service.explain_quiz_question(DOC, "easy", "document", 1, self.owner, quiz_id="quiz-a")
            second = quiz_attempt_service.explain_quiz_question(DOC, "easy", "document", 1, self.owner, quiz_id="quiz-b")
            again = quiz_attempt_service.explain_quiz_question(DOC, "easy", "document", 1, self.owner, quiz_id="quiz-a")
        self.assertEqual((first["explanation"], second["explanation"], again["explanation"]),
                         ("about quiz A", "about quiz B", "about quiz A"))
        self.assertEqual(llm.call_count, 2)          # quiz B's question 1 was not served quiz A's answer
        self.assertTrue(again["cache_hit"])
        rows = self.sql("SELECT cache_key, quiz_id FROM quiz_explanations ORDER BY quiz_id")
        self.assertEqual([row["quiz_id"] for row in rows], ["quiz-a", "quiz-b"])
        self.assertTrue(all(f"::{row['quiz_id']}::1" in row["cache_key"] for row in rows))

    def test_an_explanation_for_another_documents_quiz_id_is_refused(self):
        self.quiz("quiz-a", {"planner_version": "study_units"}, {"model_id": QWEN})
        with self.assertRaises(ValueError):
            quiz_attempt_service.explain_quiz_question(OTHER_DOC, "easy", "document", 1, self.owner, quiz_id="quiz-a")


class LegacyCleanupTests(MigrationTestCase):
    def seed(self) -> dict:
        """Known-model quizzes, unknown-model quizzes (one protected by a study session), orphans."""
        self.quiz("known", {"planner_version": "study_units"}, {"model_id": QWEN})
        self.attempt("known-attempt", "known")
        self.quiz("bench", {"planner_version": "study_units"}, benchmark="b1")          # admin data: kept
        self.quiz("legacy-1", {"planner_version": "legacy"})
        self.quiz("legacy-2", {"planner_version": "legacy"})
        self.attempt("legacy-1-attempt", "legacy-1", answers=2)
        self.insert_row("quiz_validation_events", {"validation_id": "v1", "generation_run_id": "r", "quiz_id": "legacy-1",
                                                   "document_id": DOC, "owner_id": self.owner})
        self.quiz("session-quiz", {"planner_version": "legacy"})                         # referenced by a session
        self.quiz("session-step-quiz", {"planner_version": "legacy"})
        self.attempt("step-attempt", "session-step-quiz")                                # referenced by a step
        self.attempt("orphan", None)                                                      # pre-quiz_id import
        self.attempt("orphan-in-session", None)
        self.insert_row("quiz_explanations", {"cache_key": "old-key", "document_id": DOC, "difficulty": "easy",
                                              "question_id": 1, "payload_json": "{}", "created_at": "x",
                                              "owner_id": self.owner})
        self.insert_row("quiz_explanations", {"cache_key": "new-key", "document_id": DOC, "difficulty": "easy",
                                              "question_id": 1, "payload_json": "{}", "created_at": "x",
                                              "owner_id": self.owner, "quiz_id": "known"})
        flashcards = self.flashcard_set(QWEN)
        self.insert_row("study_plans", {"plan_id": "p1", "owner_id": self.owner, "title": "Plan", "created_at": "x", "updated_at": "x"})
        self.insert_row("study_plan_materials", {"material_id": "m1", "plan_id": "p1", "owner_id": self.owner,
                                                 "document_id": DOC, "created_at": "x", "updated_at": "x"})
        session = {"owner_id": self.owner, "plan_id": "p1", "document_id": DOC, "activity_type": "quiz",
                   "scheduled_start": "2026-01-01T09:00", "scheduled_end": "2026-01-01T10:00", "duration_minutes": 60,
                   "status": "completed", "created_at": "x", "updated_at": "x"}
        self.insert_row("study_sessions", {**session, "session_id": "s1", "artifact_id": "session-quiz"})
        self.insert_row("study_sessions", {**session, "session_id": "s2", "artifact_id": None, "steps_json": json.dumps([
            {"activity_type": "flashcards", "status": "completed"},
            {"activity_type": "quiz", "status": "completed", "attempt_id": "step-attempt"},
            {"activity_type": "quiz", "status": "completed", "attempt_id": "orphan-in-session"}])})
        return {"flashcards": flashcards}

    def snapshot(self) -> dict:
        tables = ("quizzes", "quiz_questions", "quiz_options", "quiz_attempts", "quiz_attempt_answers",
                  "quiz_validation_events", "quiz_explanations", "study_sessions", "study_plans", "flashcard_sets", "flashcards")
        return {table: self.sql(f"SELECT COUNT(*) FROM {table}")[0][0] for table in tables}

    def quiz_ids(self) -> set[str]:
        return {row["quiz_id"] for row in self.sql("SELECT quiz_id FROM quizzes")}

    def attempt_ids(self) -> set[str]:
        return {row["attempt_id"] for row in self.sql("SELECT attempt_id FROM quiz_attempts")}

    def test_startup_never_deletes_unknown_model_data(self):
        self.seed()
        before = self.snapshot()
        for _ in range(2):
            quiz_store.initialize_quiz_store()
        self.assertEqual(self.snapshot(), before)

    def test_the_default_is_a_dry_run_that_reports_and_deletes_nothing(self):
        self.seed()
        before = self.snapshot()
        report = legacy_model_cleanup.run_cleanup()
        self.assertEqual(report["mode"], "dry_run")
        self.assertEqual(self.snapshot(), before)
        self.assertEqual(sorted(quiz["quiz_id"] for quiz in report["quiz_list"]), ["legacy-1", "legacy-2"])
        self.assertEqual(sorted(report["protected_quizzes"]), ["session-quiz", "session-step-quiz"])
        self.assertEqual(report["protected_attempts"], ["orphan-in-session"])
        self.assertEqual((report["quizzes"], report["attempts"], report["orphan_attempts"]), (2, 2, 1))
        self.assertEqual(report["rows"], {"quiz_attempt_answers": 3, "quiz_attempts": 2, "quiz_validation_events": 1,
                                          "quiz_explanations": 1, "quiz_options": 16, "quiz_questions": 4, "quizzes": 2})

    def test_apply_refuses_without_a_backup_and_deletes_nothing(self):
        self.seed()
        before = self.snapshot()
        with self.assertRaises(legacy_model_cleanup.CleanupRefused):
            legacy_model_cleanup.run_cleanup(apply=True)
        with patch.object(legacy_model_cleanup, "_backend", return_value=db.POSTGRES), \
             self.assertRaises(legacy_model_cleanup.CleanupRefused) as refused:
            legacy_model_cleanup.run_cleanup(apply=True, backup_dir=self.root / "backups")
        self.assertIn("pg_dump", str(refused.exception))
        self.assertEqual(self.snapshot(), before)
        self.assertFalse((self.root / "backups").exists())   # refused before writing anything

    def test_apply_backs_up_first_then_removes_only_unknown_model_data(self):
        self.seed()
        before = self.snapshot()
        report = legacy_model_cleanup.run_cleanup(apply=True, backup_dir=self.root / "backups")
        # Kept: known-model and benchmark quizzes, protected quizzes, session data, flashcards.
        self.assertEqual(self.quiz_ids(), {"known", "bench", "session-quiz", "session-step-quiz"})
        self.assertEqual(self.attempt_ids(), {"known-attempt", "step-attempt", "orphan-in-session"})
        after = self.snapshot()
        for table in ("study_sessions", "study_plans", "flashcard_sets", "flashcards"):
            self.assertEqual(after[table], before[table], table)
        self.assertEqual([row["cache_key"] for row in self.sql("SELECT cache_key FROM quiz_explanations")], ["new-key"])
        self.assertEqual(self.sql("SELECT COUNT(*) FROM quiz_validation_events")[0][0], 0)
        self.assertEqual(report["deleted"], report["rows"])
        # The backup: every deleted row as JSON, and a verified full copy holding the pre-cleanup data.
        exported = json.loads(Path(report["backup"]["rows_json"]).read_text(encoding="utf-8"))
        self.assertEqual(sorted(row["quiz_id"] for row in exported["rows"]["quizzes"]), ["legacy-1", "legacy-2"])
        self.assertEqual({table: len(rows) for table, rows in exported["rows"].items()}, report["rows"])
        with closing(sqlite3.connect(report["backup"]["database_copy"])) as copy:
            self.assertEqual(copy.execute("SELECT COUNT(*) FROM quizzes").fetchone()[0], before["quizzes"])
            self.assertEqual(copy.execute("PRAGMA integrity_check").fetchone()[0], "ok")

    def test_a_second_apply_has_nothing_left_to_do(self):
        self.seed()
        legacy_model_cleanup.run_cleanup(apply=True, backup_dir=self.root / "backups")
        after = self.snapshot()
        again = legacy_model_cleanup.run_cleanup(apply=True, backup_dir=self.root / "backups-2")
        self.assertEqual((again["deleted"], again["backup"]), ({}, None))
        self.assertEqual(self.snapshot(), after)
        self.assertFalse((self.root / "backups-2").exists())

    def test_apply_is_refused_when_the_data_changes_after_the_backup(self):
        self.seed()
        real_backup = legacy_model_cleanup._backup_sqlite

        def backup_then_write(source, target):
            real_backup(source, target)
            self.quiz("legacy-late", {"planner_version": "legacy"})   # arrives between the backup and the delete

        with patch.object(legacy_model_cleanup, "_backup_sqlite", side_effect=backup_then_write), \
             self.assertRaises(legacy_model_cleanup.CleanupRefused):
            legacy_model_cleanup.run_cleanup(apply=True, backup_dir=self.root / "backups")
        self.assertTrue({"legacy-1", "legacy-2", "legacy-late"} <= self.quiz_ids())   # rolled back: nothing deleted

    def test_large_sets_are_deleted_in_batches(self):
        for index in range(7):
            self.quiz(f"legacy-{index}", {"planner_version": "legacy"})
            self.attempt(f"attempt-{index}", f"legacy-{index}")
        with patch.object(legacy_model_cleanup, "_BATCH", 2):
            report = legacy_model_cleanup.run_cleanup(apply=True, backup_dir=self.root / "backups")
        self.assertEqual(report["deleted"]["quizzes"], 7)
        self.assertEqual(report["deleted"]["quiz_attempts"], 7)
        self.assertEqual(self.quiz_ids(), set())

    def test_the_command_line_defaults_to_a_dry_run(self):
        self.seed()
        before = self.snapshot()
        with patch("builtins.print") as printed:
            self.assertEqual(legacy_model_cleanup.main([]), 0)
        self.assertEqual(json.loads(printed.call_args.args[0])["mode"], "dry_run")
        with patch("sys.stderr"):
            self.assertEqual(legacy_model_cleanup.main(["--apply"]), 2)   # no --backup-dir: refused
        self.assertEqual(self.snapshot(), before)



POSTGRES_TEST_URL = os.getenv("AI_TUTOR_TEST_POSTGRES_URL", "").strip()


@unittest.skipUnless(POSTGRES_TEST_URL, "set AI_TUTOR_TEST_POSTGRES_URL to run against a real PostgreSQL")
class PostgresMigrationTests(unittest.TestCase):
    """The same migration and cleanup on PostgreSQL, in a throwaway schema."""

    def setUp(self):
        import psycopg
        from test_postgres_persistence import with_search_path

        self.schema = f"ai_tutor_test_{uuid4().hex[:12]}"
        with psycopg.connect(POSTGRES_TEST_URL, autocommit=True) as admin:
            admin.execute(f"CREATE SCHEMA {self.schema}")
        self.addCleanup(self.drop_schema)
        self.url = with_search_path(POSTGRES_TEST_URL, self.schema)
        environment = patch.dict(os.environ, {"DATABASE_URL": self.url})
        environment.start()
        self.addCleanup(environment.stop)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.owner = auth_store.create_user("Learner", "pg-migration@example.com", "long-password-123")["id"]
        quiz_store.initialize_quiz_store()
        flashcard_store.initialize_flashcard_store()
        study_planner_store.initialize_study_planner_store()

    def drop_schema(self):
        import psycopg

        db.close_pools()
        db._schema_ready.clear()
        assert self.schema.startswith("ai_tutor_test_")   # only ever the schema this test created
        with psycopg.connect(POSTGRES_TEST_URL, autocommit=True) as admin:
            admin.execute(f"DROP SCHEMA IF EXISTS {self.schema} CASCADE")

    def raw(self, statement: str, params=()) -> list:
        import psycopg

        with psycopg.connect(self.url, autocommit=True) as connection:
            cursor = connection.execute(statement, params)
            return cursor.fetchall() if cursor.description else []

    def restart(self) -> None:
        """A new process: PostgreSQL schema initializers run again (once per process)."""
        db.close_pools()
        db._schema_ready.clear()
        quiz_store.initialize_quiz_store()

    def test_migration_backfill_and_cleanup_on_postgres(self):
        identity = {"owner_id": self.owner, "document_id": DOC, "document_hash": "h", "flashcard_version": FLASHCARD_VERSION,
                    "model_id": QWEN, "runtime_model": "runtime", "flashcard_language": "auto"}
        qwen_set = flashcard_store.save_flashcards(identity, [{"front": "F", "back": "B", "source_chunk_ids": []}])["set_id"]
        plans = {
            "gemma": {"planner_version": "study_units", "generation_model": {"model_id": GEMMA}},
            "unknown": {"planner_version": "legacy"},
            "practice": {"planner_version": quiz_store.FLASHCARD_WRITTEN_PLANNER_VERSION, "flashcard_set_id": qwen_set},
        }
        for quiz_id, plan in plans.items():
            quiz_store.save_quiz(DOC, "easy", {"quiz_id": quiz_id, "title": quiz_id, "topic_id": "document",
                                               "assessment_plan": plan, "questions": [question(1)]}, self.owner)
        self.raw("INSERT INTO quiz_attempts (attempt_id, quiz_id, document_id, difficulty, started_at, updated_at, "
                 "student_id, is_latest) VALUES ('a1', 'unknown', %s, 'easy', 'x', 'x', %s, 0)", (DOC, self.owner))
        # Back to the pre-Phase-2 shape.
        self.raw("DROP INDEX IF EXISTS idx_quizzes_owner_document_model")
        self.raw("ALTER TABLE quizzes DROP COLUMN model_id")
        self.raw("ALTER TABLE quizzes DROP COLUMN flashcard_set_id")
        self.raw("ALTER TABLE quiz_explanations DROP COLUMN quiz_id")
        self.raw("DELETE FROM app_metadata WHERE key = %s", (quiz_store.QUIZ_MODEL_BACKFILL_KEY,))

        self.restart()
        rows = dict((row[0], (row[1], row[2])) for row in self.raw("SELECT quiz_id, model_id, flashcard_set_id FROM quizzes"))
        self.assertEqual(rows, {"gemma": (GEMMA, None), "unknown": (None, None), "practice": (QWEN, qwen_set)})
        self.assertTrue(self.raw("SELECT 1 FROM pg_indexes WHERE schemaname = %s AND indexname = 'idx_quizzes_owner_document_model'",
                                 (self.schema,)))
        self.restart()   # idempotent: a second start changes nothing and keeps one marker
        self.assertEqual(self.raw("SELECT COUNT(*) FROM app_metadata WHERE key = %s", (quiz_store.QUIZ_MODEL_BACKFILL_KEY,))[0][0], 1)
        self.assertEqual(self.raw("SELECT COUNT(*) FROM quizzes")[0][0], 3)

        dry = legacy_model_cleanup.run_cleanup()
        self.assertEqual((dry["backend"], dry["quizzes"], dry["attempts"]), (db.POSTGRES, 1, 1))
        self.assertEqual(self.raw("SELECT COUNT(*) FROM quizzes")[0][0], 3)
        with self.assertRaises(legacy_model_cleanup.CleanupRefused):   # no pg_dump confirmation
            legacy_model_cleanup.run_cleanup(apply=True, backup_dir=Path(self.temp.name))
        applied = legacy_model_cleanup.run_cleanup(apply=True, backup_dir=Path(self.temp.name), postgres_backup_confirmed=True)
        self.assertEqual(applied["deleted"]["quizzes"], 1)
        self.assertEqual(applied["deleted"]["quiz_attempts"], 1)
        self.assertIsNone(applied["backup"]["database_copy"])
        self.assertTrue(Path(applied["backup"]["rows_json"]).exists())
        self.assertEqual(sorted(row[0] for row in self.raw("SELECT quiz_id FROM quizzes")), ["gemma", "practice"])


if __name__ == "__main__":
    unittest.main()
