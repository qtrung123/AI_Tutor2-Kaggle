"""Evaluation export (read-only, one account, by document and model) and the clean evaluation reset
(dry run, confirmation, verified backup, one transaction, one account only)."""

import hashlib
import json
from unittest.mock import patch

from backend import (
    evaluation_export, evaluation_reset, google_calendar_store, indexed_document_store, summary_jobs, summary_store,
)
from tests.test_quiz_model_migration import DOC, GEMMA, OTHER_DOC, QWEN, MigrationTestCase, question
from backend import auth_store, flashcard_store, quiz_store

OTHER_EMAIL = "other@example.com"
OWNER_EMAIL = "migration@example.com"


class EvaluationTestCase(MigrationTestCase):
    def setUp(self):
        super().setUp()
        extra = [patch.object(module, "DATABASE_PATH", self.db_path) for module in (summary_store, summary_jobs)]
        for item in extra:
            item.start()
        self.patches += extra
        summary_store.initialize_summary_store()
        summary_jobs.initialize_summary_job_store()
        google_calendar_store.initialize_google_calendar_store()
        indexed_document_store.initialize_indexed_document_store()
        self.other = auth_store.create_user("Other", OTHER_EMAIL, "long-password-456")["id"]
        self.seed(self.owner, "OWNER")
        self.seed(self.other, "OTHER")

    def seed(self, owner: str, tag: str) -> None:
        """Both models' Summary, Flashcards and Quiz for DOC, a plan with a deadline and a target date,
        a session linked to Google Calendar, an attempt, and data the reset must keep."""
        saved_owner = self.owner
        self.owner = owner
        for model in (QWEN, GEMMA):
            identity = {"owner_id": owner, "document_id": DOC, "document_hash": "h", "summary_version": "v",
                        "model_id": model, "runtime_model": f"{model}-runtime"}
            summary_store.save_summary(identity, [{"topic_id": "section_1", "topic_name": f"{tag} heading {model}", "overview": "Lead.",
                                                   "subsections": [{"subtopic_id": "s1", "subtopic_name": "",
                                                                    "content": {"type": "bullets", "items": [f"{tag} point"]}}],
                                                   "grounding_warnings": []}],
                                       {"overview": f"{tag} overview {model}", "key_takeaways": ["Takeaway"]},
                                       {"llm_calls": 2, "generation_total_ms": 4200})
            set_identity = {"owner_id": owner, "document_id": DOC, "document_hash": "h", "flashcard_version": "v",
                            "model_id": model, "runtime_model": "runtime", "flashcard_language": "auto"}
            set_id = flashcard_store.save_flashcards(set_identity, [{"front": f"{tag} front {model}", "back": "Back",
                                                                     "source_chunk_ids": ["c1"]}],
                                                     {"llm_calls": 1, "generation_total_ms": 1500} if model == GEMMA else None)["set_id"]
            self.quiz(f"{tag}-quiz-{model}", {"generation_timings_ms": {"generation_total_ms": 9000}, "llm_calls": 3,
                                              "requested_count": 2, "actual_count": 2},
                      generation_model={"model_id": model}, questions=[
                          {**question(1, explanation=f"{tag} because"), "source_chunk_ids": ["c1"]}, question(2)])
            with self.connect() as connection:
                connection.execute("UPDATE quizzes SET flashcard_set_id = ? WHERE quiz_id = ?", (set_id, f"{tag}-quiz-{model}"))
        self.attempt(f"{tag}-attempt", f"{tag}-quiz-{QWEN}")
        self.insert_row("study_plans", {"plan_id": f"{tag}-plan", "owner_id": owner, "title": "Plan", "created_at": "t", "updated_at": "t",
                                        "model_id": QWEN})
        self.insert_row("study_plan_materials", {"material_id": f"{tag}-m", "plan_id": f"{tag}-plan", "owner_id": owner, "document_id": DOC,
                                                 "deadline": "2026-12-30", "goal_type": "deadline", "target_date": "2026-12-20",
                                                 "created_at": "t", "updated_at": "t"})
        self.insert_row("study_sessions", {"session_id": f"{tag}-s", "owner_id": owner, "plan_id": f"{tag}-plan", "document_id": DOC,
                                           "activity_type": "quiz", "scheduled_start": "a", "scheduled_end": "b", "duration_minutes": 30,
                                           "created_at": "t", "updated_at": "t"})
        self.insert_row("google_calendar_event_links", {"owner_id": owner, "session_id": f"{tag}-s", "calendar_id": "cal",
                                                        "google_event_id": f"{tag}-event"})
        self.insert_row("google_calendar_connections", {"owner_id": owner, "encrypted_refresh_token": "x", "connected_at": "t",
                                                        "updated_at": "t"})
        self.insert_row("availability_slots", {"availability_id": f"{tag}-a", "owner_id": owner, "start_at": "18:00",
                                               "end_at": "20:00", "created_at": "t"})
        self.insert_row("indexed_documents", {"owner_id": owner, "document_id": DOC, "display_name": f"{tag} Notes",
                                              "file_hash": "h", "chunk_count": 3, "storage_path": "p", "created_at": "t",
                                              "updated_at": "t"})
        self.owner = saved_owner

    def count(self, table: str, owner: str, column: str = "owner_id") -> int:
        return self.sql(f"SELECT COUNT(*) AS n FROM {table} WHERE {column} = ?", (owner,))[0]["n"]

    def db_digest(self) -> str:
        return hashlib.sha256(self.db_path.read_bytes()).hexdigest()


class EvaluationExportTests(EvaluationTestCase):
    EVIDENCE = {"c1": {"chunk_id": "c1", "chunk_index": 0, "page": 3, "text": "Evidence passage."}}

    def export(self, **kwargs):
        with patch.object(evaluation_export, "_chunk_evidence", return_value=self.EVIDENCE):
            return evaluation_export.build_export(self.owner, **kwargs)

    def test_export_groups_every_artifact_by_document_and_model(self):
        export = self.export()
        [document] = export["documents"]
        self.assertEqual((document["document_id"], document["title"]), (DOC, "OWNER Notes"))
        self.assertEqual([model["model_id"] for model in document["models"]], [GEMMA, QWEN])
        for model in document["models"]:
            self.assertEqual(model["counts"], {"summaries": 1, "flashcard_sets": 1, "flashcards": 1, "quizzes": 1, "quiz_questions": 2,
                                              "chat_answers": 0, "chat_fallback_answers": 0})
            self.assertEqual({item["model_id"] for item in model["summaries"] + model["flashcard_sets"] + model["quizzes"]},
                             {model["model_id"]})   # provenance kept per artifact
        gemma = document["models"][0]
        quiz = gemma["quizzes"][0]
        self.assertEqual(quiz["generation_duration_ms"], 9000)
        self.assertTrue(quiz["flashcard_set_id"])
        first = quiz["questions"][0]
        self.assertEqual((first["options"], first["correct_answer"], first["explanation"]),
                         (["A. a", "B. b", "C. c", "D. d"], "A", "OWNER because"))
        self.assertEqual(first["source_evidence"][0]["text"], "Evidence passage.")
        self.assertEqual(gemma["flashcard_sets"][0]["generation_duration_ms"], 1500)
        self.assertIsNone(document["models"][1]["flashcard_sets"][0]["generation_duration_ms"])   # not recorded
        self.assertEqual(gemma["summaries"][0]["generation_duration_ms"], 4200)
        self.assertEqual(gemma["summaries"][0]["final_summary"]["overview"], f"OWNER overview {GEMMA}")

    def test_export_never_contains_another_accounts_data(self):
        text = json.dumps(self.export(), default=str)
        self.assertIn("OWNER", text)
        self.assertNotIn("OTHER", text)
        self.assertNotIn(self.other, text)

    def test_model_and_document_filters(self):
        export = self.export(model_ids=[QWEN])
        self.assertEqual([model["model_id"] for model in export["documents"][0]["models"]], [QWEN])
        self.assertEqual(self.export(document_ids=[OTHER_DOC])["documents"], [])

    def test_export_is_read_only(self):
        before = self.db_digest()
        self.export()
        self.assertEqual(self.db_digest(), before)

    def test_markdown_shows_content_answers_evidence_and_durations(self):
        markdown = evaluation_export.render_markdown(self.export())
        for text in ("## OWNER Notes", f"### Model `{GEMMA}`", f"OWNER overview {QWEN}", "OWNER point",
                     f"**Q:** OWNER front {GEMMA}", "✅ A. A. a", "**Correct answer:** A", "**Explanation:** OWNER because",
                     "page 3: > Evidence passage.", "Generation duration: 9.0 s (9000 ms)", "Generation duration: not recorded"):
            self.assertIn(text, markdown)

    def test_evidence_is_best_effort_and_owner_checked(self):
        with patch.object(evaluation_export, "_chunk_evidence", side_effect=RuntimeError("no store")):
            export = evaluation_export.build_export(self.owner)
        card = export["documents"][0]["models"][0]["flashcard_sets"][0]["cards"][0]
        self.assertEqual((card["source_chunk_ids"], card["source_evidence"]), (["c1"], None))
        self.assertIn(DOC, export["source_evidence"]["unavailable_documents"])

        class Store:
            def get(self, where):
                return {"ids": ["v1", "v2"], "documents": ["mine", "theirs"],
                        "metadatas": [{"owner_id": "me", "chunk_id": "c1", "page": 1}, {"owner_id": "else", "chunk_id": "c2"}]}

        with patch("backend.vector_store.get_vectorstore", return_value=Store()):
            evidence = evaluation_export._chunk_evidence("me", DOC)
        self.assertEqual(evidence["c1"]["text"], "mine")
        self.assertNotIn("c2", evidence)

    def test_cli_writes_json_markdown_and_one_file_per_model(self):
        with patch.object(evaluation_export, "_chunk_evidence", return_value=self.EVIDENCE):
            self.assertEqual(evaluation_export.main(["--email", OWNER_EMAIL.upper(), "--out", str(self.root / "exports")]), 0)
        [folder] = list((self.root / "exports").iterdir())
        self.assertTrue((folder / "export.json").is_file() and (folder / "export.md").is_file())
        self.assertEqual(sorted(path.name for path in (folder / "by-document" / "notes.pdf").iterdir()), [f"{GEMMA}.md", f"{QWEN}.md"])
        self.assertEqual(json.loads((folder / "export.json").read_text(encoding="utf-8"))["account"]["email"], OWNER_EMAIL)
        self.assertEqual(evaluation_export.main(["--email", "nobody@example.com", "--out", str(self.root / "x")]), 2)


class EvaluationResetTests(EvaluationTestCase):
    RESET = ("document_summaries", "flashcard_sets", "flashcards", "quizzes", "study_plans", "study_plan_materials",
             "study_sessions", "google_calendar_event_links")
    KEPT = ("indexed_documents", "availability_slots", "google_calendar_connections")

    def snapshot(self, owner):
        return {table: self.count(table, owner) for table in self.RESET + self.KEPT} | {
            "quiz_attempts": self.count("quiz_attempts", owner, "student_id")}

    def test_dry_run_reports_and_changes_nothing(self):
        before = self.db_digest()
        report = evaluation_reset.run_reset(email=OWNER_EMAIL)
        self.assertEqual(report["mode"], "dry_run")
        self.assertEqual(report["will_delete"]["quizzes"], 2)
        self.assertEqual(report["will_delete"]["quiz_questions"], 4)
        self.assertEqual(report["will_delete"]["quiz_attempts"], 1)
        self.assertEqual(report["will_delete"]["study_plan_materials"], 1)
        self.assertEqual(report["kept_for_account"]["indexed_documents"], 1)
        self.assertEqual(self.db_digest(), before)

    def test_apply_is_refused_without_confirmation_or_backup(self):
        before = self.db_digest()
        for kwargs in ({}, {"confirm": OTHER_EMAIL}, {"confirm": OWNER_EMAIL}):
            with self.assertRaises(evaluation_reset.ResetRefused):
                evaluation_reset.run_reset(email=OWNER_EMAIL, apply=True, **kwargs)
        with patch.object(evaluation_reset, "_backend", return_value="postgres"), self.assertRaises(evaluation_reset.ResetRefused) as refused:
            evaluation_reset.run_reset(email=OWNER_EMAIL, apply=True, confirm=OWNER_EMAIL, backup_dir=self.root / "b")
        self.assertIn("pg_dump", str(refused.exception))
        with self.assertRaises(evaluation_reset.ResetRefused):
            evaluation_reset.run_reset(email="nobody@example.com")
        self.assertEqual(self.db_digest(), before)

    def test_apply_resets_only_the_selected_account_after_a_verified_backup(self):
        other_before = self.snapshot(self.other)
        users_before = self.sql("SELECT COUNT(*) AS n FROM users")[0]["n"]
        report = evaluation_reset.run_reset(email=OWNER_EMAIL, apply=True, confirm=OWNER_EMAIL, backup_dir=self.root / "backups")
        self.assertEqual(report["deleted"], report["will_delete"])
        after = self.snapshot(self.owner)
        self.assertEqual({table: after[table] for table in self.RESET + ("quiz_attempts",)},
                         {table: 0 for table in self.RESET + ("quiz_attempts",)})
        self.assertEqual({table: after[table] for table in self.KEPT}, {table: 1 for table in self.KEPT})
        self.assertEqual(self.sql("SELECT COUNT(*) AS n FROM users")[0]["n"], users_before)   # accounts kept
        self.assertEqual(self.snapshot(self.other), other_before)   # the other account is untouched
        self.assertEqual(self.sql("SELECT COUNT(*) AS n FROM quiz_questions WHERE quiz_id LIKE 'OTHER-%'")[0]["n"], 4)
        backup = json.loads(open(report["backup"]["rows_json"], encoding="utf-8").read())
        self.assertEqual(len(backup["rows"]["study_plan_materials"]), 1)
        self.assertEqual(backup["rows"]["study_plan_materials"][0]["target_date"], "2026-12-20")
        import sqlite3
        from contextlib import closing
        with closing(sqlite3.connect(report["backup"]["database_copy"])) as copy:
            self.assertEqual(copy.execute("SELECT COUNT(*) FROM quizzes WHERE owner_id = ?", (self.owner,)).fetchone()[0], 2)
        again = evaluation_reset.run_reset(email=OWNER_EMAIL, apply=True, confirm=OWNER_EMAIL, backup_dir=self.root / "b2")
        self.assertEqual((again["total_rows"], again["deleted"]), (0, {}))

    def test_changed_data_after_the_backup_rolls_back(self):
        real_backup = evaluation_reset._backup_sqlite

        def backup_then_change(*args):
            real_backup(*args)
            self.flashcard_set(QWEN)   # a new row appears after the backup was written

        before = self.snapshot(self.owner)
        with patch.object(evaluation_reset, "_backup_sqlite", side_effect=backup_then_change), \
                self.assertRaises(evaluation_reset.ResetRefused):
            evaluation_reset.run_reset(email=OWNER_EMAIL, apply=True, confirm=OWNER_EMAIL, backup_dir=self.root / "backups")
        after = self.snapshot(self.owner)
        new = ("flashcard_sets", "flashcards")   # the one set (and its card) added after the backup
        self.assertEqual([after[table] for table in new], [before[table] + 1 for table in new])
        self.assertEqual({k: v for k, v in after.items() if k not in new}, {k: v for k, v in before.items() if k not in new})

    def test_cli_dry_run_and_refusal_exit_codes(self):
        self.assertEqual(evaluation_reset.main(["--email", OWNER_EMAIL]), 0)
        self.assertEqual(evaluation_reset.main(["--email", OWNER_EMAIL, "--apply"]), 2)
