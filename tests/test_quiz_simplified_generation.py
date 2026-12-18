"""Task 6: one balanced easy-to-medium quiz level, always sized automatically.

Learners no longer pick a difficulty or a question count. The learner routes always ask for the
balanced level (shared by Qwen and Gemma) with an automatic size, even when an older page or a
legacy quiz's regeneration still sends a difficulty or a count. A balanced quiz is stored in the
existing "medium" slot (the quizzes table only allows easy/medium/difficult), so older quizzes,
retakes, attempts and the Study Planner keep working. The internal metrics (requested count,
partial status) are still stored for benchmarking; only the learner UI stops showing them.
"""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from quiz_fixtures import FakeModel, candidates, make_chunks

from backend import model_registry, quiz_attempt_service, quiz_service
from backend.api import quiz_generation
from backend.api.quiz_generation import QuizGenerateRequest, QuizRegenerateRequest
from backend.quiz_common import QUIZ_GENERATION_STRATEGY, stored_difficulty
from backend.quiz_units import _DIFFICULTY_CONTRACTS
from frontend_source import frontend_script_text

QWEN = "hf.co/bartowski/Qwen2.5-7B-Instruct-GGUF:Q4_K_M"
DOCUMENT = {"id": "lecture.pdf", "title": "Lecture", "hash": "hash"}
USER = {"id": "owner-1", "role": "user"}


class _Recorded(Exception):
    pass


class LearnerRoutesTests(unittest.TestCase):
    """Whatever an older page sends, the learner routes ask for the balanced level and AI Auto."""

    def call(self, route, *args):
        calls = []

        def record(*_args, **kwargs):
            calls.append(kwargs)
            raise _Recorded()

        with (
            patch.object(quiz_generation, "_require_flashcards"),
            patch.object(quiz_generation, "prepare_generation_model"),   # never touch Ollama in a test
            patch.object(quiz_generation, "resolve_generation_model", side_effect=lambda model_id: model_id),
            patch.object(quiz_generation, "generate_quiz", side_effect=record),
        ):
            try:
                route(*args, current_user=USER)
            except Exception:   # the recorder aborts the route: only the call matters here
                pass
        self.assertEqual(len(calls), 1)
        return calls[0]

    def test_generate_ignores_a_sent_difficulty_and_count(self):
        for sent in ({}, {"difficulty": "easy", "question_count": 25}, {"difficulty": "difficult", "question_count": 5}):
            with self.subTest(sent=sent):
                request = QuizGenerateRequest(document_id="lecture.pdf", assessment_scope="document", quiz_name="Quiz",
                                              model_id="qwen-2.5-7b", **sent)
                call = self.call(quiz_generation.quiz_generate, request)
                self.assertEqual(call["difficulty"], "balanced")
                self.assertIsNone(call["question_count"])

    def test_regenerating_a_legacy_quiz_creates_a_balanced_one(self):
        # An older "easy, 12 questions" quiz's Regenerate still sends its own settings.
        request = QuizRegenerateRequest(assessment_scope="document", difficulty="easy", question_count=12, model_id="gemma3-12b")
        call = self.call(quiz_generation.quiz_regenerate, "lecture.pdf", request)
        self.assertEqual(call["difficulty"], "balanced")
        self.assertIsNone(call["question_count"])
        self.assertEqual(call["flashcard_model_id"], "gemma3-12b")   # same-model flashcards are still required

    def test_the_request_models_no_longer_require_a_difficulty(self):
        self.assertIsNone(QuizGenerateRequest(document_id="d.pdf", assessment_scope="document", quiz_name="Q").difficulty)
        self.assertIsNone(QuizRegenerateRequest(assessment_scope="document").difficulty)
        with self.assertRaises(ValueError):   # "balanced" is a backend level, never a stored or sent value
            QuizGenerateRequest(document_id="d.pdf", assessment_scope="document", quiz_name="Q", difficulty="balanced")


class BalancedLevelTests(unittest.TestCase):
    def test_balanced_has_its_own_contract_and_is_stored_as_medium(self):
        contract = Path(__file__).resolve().parents[1] / "prompts" / _DIFFICULTY_CONTRACTS["balanced"]
        text = contract.read_text(encoding="utf-8")
        self.assertIn("BALANCED (easy to medium)", text)
        self.assertIn("Never require combining several facts", text)
        self.assertEqual(stored_difficulty("balanced"), "medium")
        for level in ("easy", "medium", "difficult"):   # the benchmark's explicit levels are unchanged
            self.assertEqual(stored_difficulty(level), level)

    def test_qwen_and_gemma_receive_the_same_balanced_instructions(self):
        with patch.object(model_registry, "_is_installed", return_value=True):
            gemma = model_registry.resolve_generation_model("gemma3-12b")
        prompts = {}
        for reference in (QWEN, gemma):
            FakeModel.reset([{"questions": candidates(range(15))}])
            with (
                patch.object(quiz_service, "ChatOllama", FakeModel),
                patch.object(quiz_service, "save_quiz_validation_event"),
                patch.object(quiz_service, "save_quiz", side_effect=lambda _d, _x, quiz, _o: quiz),
            ):
                quiz_service._generate_quiz_from_units(
                    document=DOCUMENT, chunks=make_chunks(12, 2), difficulty="balanced", owner_id="owner",
                    model_id=reference, regenerate=False, question_count=None,
                )
            prompts[reference] = "\n".join(FakeModel.prompts)
        for reference, text in prompts.items():
            with self.subTest(model=reference):
                self.assertIn("BALANCED (easy to medium)", text)
                self.assertIn("easy-to-medium", text)
                self.assertNotIn("Difficulty DIFFICULT", text)


class StoredBalancedQuizTests(unittest.TestCase):
    """Real SQLite database: nothing in the persistence layer is patched."""

    def setUp(self):
        from backend import quiz_store
        self.temp = tempfile.TemporaryDirectory()
        self.patch = patch.object(quiz_store, "DATABASE_PATH", Path(self.temp.name) / "quiz.db")
        self.patch.start()
        self.store = quiz_store

    def tearDown(self):
        self.patch.stop()
        self.temp.cleanup()

    def generate(self, difficulty, question_count=None, replies=None, regenerate=False):
        FakeModel.reset(replies or [{"questions": candidates(range(15))}])
        with (
            patch.object(quiz_service, "_document_lookup", return_value={DOCUMENT["id"]: DOCUMENT}),
            patch.object(quiz_service, "get_document_chunks", return_value=make_chunks(12, 2)),
            patch.object(quiz_service, "ChatOllama", FakeModel),
        ):
            return quiz_service.generate_quiz(DOCUMENT["id"], difficulty, "document", question_count=question_count,
                                              quiz_name="Quiz", model_id=QWEN, regenerate=regenerate)

    def load(self, *args, **kwargs):
        with patch.object(quiz_attempt_service, "_document_lookup", return_value={DOCUMENT["id"]: DOCUMENT}):
            return quiz_attempt_service.load_quiz_with_attempt(*args, **kwargs)

    def stored_plan(self, quiz_id):
        with self.store._connect() as connection:
            row = connection.execute("SELECT difficulty, assessment_plan_json FROM quizzes WHERE quiz_id = ?", (quiz_id,)).fetchone()
        return row[0], json.loads(row[1])

    def test_a_balanced_quiz_is_saved_in_the_medium_slot_with_its_strategy(self):
        quiz = self.generate("balanced")
        self.assertEqual(quiz["difficulty"], "medium")
        difficulty, plan = self.stored_plan(quiz["quiz_id"])
        self.assertEqual(difficulty, "medium")
        self.assertEqual(plan["generation_strategy"], QUIZ_GENERATION_STRATEGY)
        self.assertEqual(plan["difficulty_level"], "balanced")
        # Question-level difficulty stays one of the three stored values (attempt analytics rely on it).
        self.assertTrue({question["difficulty"] for question in quiz["questions"]} <= {"easy", "medium", "difficult"})
        # Loadable exactly like any medium quiz (retake, resume and the planner send the stored value).
        detail = self.load(DOCUMENT["id"], "medium", "document", quiz_id=quiz["quiz_id"])
        self.assertEqual(detail["quiz"]["quiz_id"], quiz["quiz_id"])

    def test_a_shorter_balanced_quiz_still_records_its_internal_metrics(self):
        quiz = self.generate("balanced", replies=[{"questions": candidates(range(8))}, {"questions": []}, {"questions": []}])
        self.assertEqual(len(quiz["questions"]), 8)
        _difficulty, plan = self.stored_plan(quiz["quiz_id"])
        self.assertGreater(plan["requested_count"], 8)   # kept for benchmarking, never shown to learners
        self.assertTrue(plan["partial"])

    def test_no_usable_questions_is_still_a_failure(self):
        with self.assertRaises(Exception):
            self.generate("balanced", replies=[{"questions": []}] * 6)

    def test_the_benchmark_keeps_its_explicit_difficulty_and_count(self):
        quiz = self.generate("easy", question_count=12)
        difficulty, plan = self.stored_plan(quiz["quiz_id"])
        self.assertEqual((difficulty, len(quiz["questions"]), plan["requested_count"]), ("easy", 12, 12))
        self.assertNotEqual(plan.get("generation_strategy"), QUIZ_GENERATION_STRATEGY)

    def test_an_older_medium_quiz_is_not_reused_as_a_balanced_one(self):
        legacy = self.generate("medium", question_count=12)
        balanced = self.generate("balanced")   # same slot, but not the same strategy: generated anew
        self.assertNotEqual(balanced["quiz_id"], legacy["quiz_id"])
        # The older quiz is kept and still opens with its own stored difficulty.
        detail = self.load(DOCUMENT["id"], "medium", "document", quiz_id=legacy["quiz_id"])
        self.assertEqual(detail["quiz"]["quiz_id"], legacy["quiz_id"])

    def test_an_older_easy_quiz_still_opens(self):
        legacy = self.generate("easy", question_count=12)
        detail = self.load(DOCUMENT["id"], "easy", "document", quiz_id=legacy["quiz_id"])
        self.assertEqual(detail["quiz"]["difficulty"], "easy")


class SimplifiedPageTests(unittest.TestCase):
    def test_the_page_sends_no_difficulty_or_count_and_shows_no_shortfall(self):
        script = frontend_script_text()
        request = script.split("function selectedQuizGenerationRequest() {")[1].split("\n}\n")[0]
        self.assertNotIn("difficulty", request)
        self.assertNotIn("question_count", request)
        for removed in ("quizPartialSuffix", "requested questions", "Grounded quality was prioritized", "questions generated",
                        "QUIZ_CUSTOM_MIN_QUESTIONS", "renderQuizDifficultySegments", "quizHistoryDifficultyFilter"):
            self.assertNotIn(removed, script)
        self.assertIn("showToast(`Quiz created${otherModel} with ${actual} questions`)", script)

    def test_the_create_quiz_drawer_shows_the_model_in_one_row(self):
        script = (Path(__file__).resolve().parents[1] / "frontend" / "app.js").read_text(encoding="utf-8")
        self.assertIn('class="quiz-sheet-model-summary quiz-sheet-model-row"', script)
        self.assertNotIn("quiz-sheet-model-hint", script)


if __name__ == "__main__":
    unittest.main()
