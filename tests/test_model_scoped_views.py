"""Phase 3 of model-isolated learning: model-scoped reads. With ?model_id= the Summary, Flashcards,
Quiz Library, quiz history, scores, document study state, dashboard and progress show only the
selected model's work; unknown-model quizzes never count for any model; switching back restores the
previous model's view unchanged. Without model_id the reads stay model-agnostic (the Study Planner's
view), and owner isolation is unchanged."""

import unittest

from fastapi.testclient import TestClient

from planner_fixtures import HASH, PlannerDatabaseMixin
from backend import flashcard_store, quiz_store, study_planner_store, summary_store
from backend.document_study_state import get_document_study_state
from backend.flashcard_service import FLASHCARD_VERSION
from backend.main import app
from backend.summary_service import SUMMARY_VERSION

QWEN, GEMMA = "qwen-2.5-7b", "gemma3-12b"
QUERY = "utc_offset_minutes=0&local_now=2026-09-24T12:00:00"


class ModelScopedViewTests(PlannerDatabaseMixin, unittest.TestCase):
    def setUp(self):
        self.start_planner_database()
        self.alice, self.bob = self.user("Alice"), self.user("Bob")
        self.add_document(self.alice, "doc", "Lecture")
        self.add_document(self.bob, "doc", "Bob's lecture")
        self.client = TestClient(app)
        response = self.client.post("/api/auth/login", json={"email": "alice-planner@example.com", "password": "long-password-x"})
        self.assertEqual(response.status_code, 200, response.text)
        # Qwen: summary, 6 cards, a quiz retaken 40% -> 50%, plus flashcard practice (never the assessment score).
        self.summary(self.alice, QWEN)
        self.cards(self.alice, QWEN, 6)
        self.quiz(self.alice, "q-qwen", QWEN, [4, 5])
        self.quiz(self.alice, "q-qwen-practice", QWEN, [10], practice=True)
        # Gemma: 3 cards and a strong quiz, no summary.
        self.cards(self.alice, GEMMA, 3)
        self.quiz(self.alice, "q-gemma", GEMMA, [9])
        # A legacy quiz of unknown model with the newest, best score: never any model's progress.
        self.quiz(self.alice, "q-legacy", None, [10])
        # Bob's Gemma work in the same document id: never Alice's.
        self.quiz(self.bob, "q-bob", GEMMA, [1])

    # ---- data -------------------------------------------------------------------------------------
    def summary(self, owner, model_id):
        summary_store.save_summary({"owner_id": owner, "document_id": "doc", "document_hash": HASH,
                                    "summary_version": SUMMARY_VERSION, "model_id": model_id, "runtime_model": "r"}, [], {}, {})

    def cards(self, owner, model_id, count):
        flashcard_store.save_flashcards({"owner_id": owner, "document_id": "doc", "document_hash": HASH,
                                         "flashcard_version": FLASHCARD_VERSION, "model_id": model_id, "runtime_model": "r"},
                                        [{"front": f"Q{i}", "back": f"A{i}"} for i in range(count)])

    def quiz(self, owner, quiz_id, model_id, scores, practice=False):
        self.add_quiz(owner, "doc", quiz_id)
        with quiz_store._connect() as connection:
            connection.execute("UPDATE quizzes SET model_id = ?, planner_version = ? WHERE quiz_id = ?",
                               (model_id, quiz_store.FLASHCARD_WRITTEN_PLANNER_VERSION if practice else "study_units", quiz_id))
        for score in scores:
            self.add_attempt(owner, "doc", quiz_id, score=score, answered=10, completed=True)

    def get(self, path, **params):
        query = "&".join(f"{key}={value}" for key, value in params.items())
        response = self.client.get(f"{path}?{query}" if query else path)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def views(self, model_id):
        """Everything a model-scoped screen reads, for one model."""
        statuses = self.get("/api/quizzes", model_id=model_id)
        progress = self.get("/api/progress/documents/doc", utc_offset_minutes=0, local_now="2026-09-24T12:00:00", model_id=model_id)
        dashboard = self.get("/api/dashboard", model_id=model_id)
        return {
            "library": sorted(variant["quiz_id"] for variant in statuses[0]["variants"]),
            "flashcard_count": statuses[0]["flashcard_count"],
            "history": sorted((item["quiz_id"], item["percentage"], item["model_id"])
                              for item in self.get("/api/quiz-history", document_id="doc", model_id=model_id)),
            "learning": progress["learning"]["state"],
            "latest": progress["quiz"]["latest"] and progress["quiz"]["latest"]["percentage"],
            "attempts": [attempt["percentage"] for attempt in progress["quiz"]["attempts"]],
            "study_pack": progress["study_pack"],
            "progress_model": progress["model_id"],
            "answered_questions": dashboard["metrics"]["answered_questions"],
            "performance": dashboard["metrics"]["current_quiz_performance"],
            "dashboard_model": dashboard["model_id"],
        }

    # ---- tests ------------------------------------------------------------------------------------
    def test_each_model_sees_only_its_own_artifacts_and_progress(self):
        qwen = self.views(QWEN)
        self.assertEqual(qwen["library"], ["q-qwen", "q-qwen-practice"])
        self.assertEqual(qwen["flashcard_count"], 6)
        self.assertEqual(qwen["history"], [("q-qwen", 40, QWEN), ("q-qwen", 50, QWEN), ("q-qwen-practice", 100, QWEN)])
        self.assertEqual((qwen["learning"], qwen["latest"], qwen["attempts"]), ("needs_review", 50.0, [40.0, 50.0]))
        self.assertEqual(qwen["study_pack"], {"summary_ready": True, "flashcard_count": 6, "quiz_count": 1})
        self.assertEqual((qwen["progress_model"], qwen["dashboard_model"]), (QWEN, QWEN))

        gemma = self.views(GEMMA)
        self.assertEqual(gemma["library"], ["q-gemma"])                       # never Bob's Gemma quiz
        self.assertEqual(gemma["flashcard_count"], 3)
        self.assertEqual(gemma["history"], [("q-gemma", 90, GEMMA)])
        self.assertEqual((gemma["learning"], gemma["latest"], gemma["attempts"]), ("on_track", 90.0, [90.0]))
        self.assertEqual(gemma["study_pack"], {"summary_ready": False, "flashcard_count": 3, "quiz_count": 1})

    def test_unknown_model_quizzes_never_count_for_any_model(self):
        for model_id in (QWEN, GEMMA):
            view = self.views(model_id)
            self.assertNotIn("q-legacy", view["library"])
            self.assertFalse(any(quiz_id == "q-legacy" for quiz_id, _, _ in view["history"]))
            self.assertNotEqual(view["latest"], 100.0)    # its newest 100% is no model's latest score
        # The model-agnostic (planner) view still sees it: nothing was deleted or hidden from storage.
        self.assertEqual(get_document_study_state(self.alice, "doc").quiz.latest_completed.quiz_id, "q-legacy")

    def test_switching_qwen_to_gemma_and_back_restores_the_same_view(self):
        first = self.views(QWEN)
        self.assertNotEqual(self.views(GEMMA), first)
        self.assertEqual(self.views(QWEN), first)

    def test_dashboard_counts_only_the_selected_models_assessment_answers_and_scores(self):
        qwen, gemma = self.views(QWEN), self.views(GEMMA)
        self.assertEqual(qwen["answered_questions"], 0)        # the fixture's attempts record no answer rows
        self.assertEqual(qwen["performance"]["average_percentage"], 50.0)
        self.assertEqual(gemma["performance"]["average_percentage"], 90.0)

    def test_batch_progress_is_model_scoped_too(self):
        batch = self.get("/api/progress/documents", utc_offset_minutes=0, document_ids="doc", model_id=GEMMA)
        self.assertEqual(batch["documents"]["doc"]["quiz"]["latest"]["percentage"], 90.0)
        self.assertEqual(batch["documents"]["doc"]["model_id"], GEMMA)

    def test_without_model_id_the_reads_stay_model_agnostic(self):
        statuses = self.get("/api/quizzes")
        self.assertEqual(sorted(v["quiz_id"] for v in statuses[0]["variants"]), ["q-gemma", "q-legacy", "q-qwen", "q-qwen-practice"])
        history = self.get("/api/quiz-history", document_id="doc")
        self.assertEqual({item["quiz_id"] for item in history}, {"q-gemma", "q-legacy", "q-qwen", "q-qwen-practice"})
        self.assertIsNone(self.get("/api/progress/documents/doc", utc_offset_minutes=0)["model_id"])

    def test_the_planner_state_is_unchanged_by_model_scoping(self):
        plan = study_planner_store.create_plan(self.alice, "Exams")
        study_planner_store.add_material(self.alice, plan["plan_id"], "doc")
        state = get_document_study_state(self.alice, "doc", plan_id=plan["plan_id"])
        self.assertEqual(state.quiz.quiz_count, 3)                   # Qwen, Gemma and legacy assessment quizzes
        self.assertEqual(state.learning_state, "on_track")           # the newest result of any model (legacy 100%)

    def test_an_unknown_model_id_is_refused(self):
        for path in ("/api/quizzes", "/api/quiz-history", "/api/dashboard", "/api/progress/documents/doc",
                     "/api/progress/documents"):
            extra = "&utc_offset_minutes=0" if "progress" in path else ""
            response = self.client.get(f"{path}?model_id=not-a-model{extra}")
            self.assertEqual(response.status_code, 400, (path, response.text))

    def test_a_registered_model_not_offered_here_is_still_readable(self):
        # Gemma is registered but not an enabled generation model in this local setup: its work stays readable.
        self.assertEqual(self.views(GEMMA)["library"], ["q-gemma"])

    def test_store_filters(self):
        self.assertEqual(list(quiz_store.list_document_quizzes("doc", self.alice, model_id=GEMMA)), ["q-gemma"])
        activity = quiz_store.get_document_quiz_activity("doc", self.alice, QWEN)
        self.assertEqual([quiz["quiz_id"] for quiz in activity["quizzes"]], ["q-qwen"])     # practice is not assessment
        self.assertEqual({row["quiz_id"] for row in activity["completed_attempts"]}, {"q-qwen"})
        grouped = quiz_store.list_completed_attempts_by_document(self.alice, ["doc"], GEMMA)
        self.assertEqual([row["quiz_id"] for row in grouped["doc"]], ["q-gemma"])
        self.assertEqual(quiz_store.get_quiz_models(["q-qwen", "q-legacy", "q-bob"], self.alice), {"q-qwen": QWEN, "q-legacy": None})
        self.assertEqual(summary_store.get_latest_summary_info(self.alice, "doc", HASH, SUMMARY_VERSION, GEMMA), None)
        self.assertEqual(flashcard_store.get_latest_flashcard_set_info(self.alice, "doc", HASH, FLASHCARD_VERSION, GEMMA)["card_count"], 3)


if __name__ == "__main__":
    unittest.main()
