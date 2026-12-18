"""Phase 1 of model-isolated learning: a quiz for a model needs, and is built from, only the flashcards
THAT model generated for the document (Qwen's flashcards never count for a Gemma quiz, and the reverse).

Covers the store reads (newest set per model, a set of another model is never returned), the quiz
prerequisite on POST /api/quiz/generate and /regenerate, the per-model flashcard_count the Quiz tab
gates on, practice quizzes, the flashcards generate_quiz builds from, the admin benchmark's deliberate
shared set, and that a saved quiz is never reused across models. Real SQLite, no LLM."""

import unittest
from unittest.mock import patch

from backend import flashcard_store, model_registry, quiz_service
from backend.flashcard_service import FLASHCARD_VERSION
from test_flashcard_written_quiz import CARDS, DOC
from test_quiz_generation_tracking import quiz_result
from test_quiz_multi_blank import QuizDbTestCase

QWEN, GEMMA = "qwen-2.5-7b", "gemma3-12b"
GEMMA_CARDS = CARDS[:6]


def save_model_cards(owner_id: str, model_id: str, cards=GEMMA_CARDS) -> dict:
    identity = {"owner_id": owner_id, "document_id": DOC, "document_hash": "hash-1",
                "flashcard_version": FLASHCARD_VERSION, "model_id": model_id,
                "runtime_model": model_registry.resolve_generation_model(model_id), "flashcard_language": "auto"}
    return flashcard_store.save_flashcards(identity, [
        {"front": front, "back": back, "source_chunk_ids": chunks} for front, back, chunks in cards])


class ModelScopedFlashcardTests(QuizDbTestCase):
    """The harness saves the default model's (Qwen's) ten flashcards for DOC; Gemma has none yet."""

    def setUp(self):
        super().setUp()
        models = patch.object(model_registry, "GENERATION_MODELS", (QWEN, GEMMA))
        models.start()
        self.addCleanup(models.stop)

    def generate_body(self, model_id, **extra):
        return {"document_id": DOC, "assessment_scope": "document", "difficulty": "easy", "quiz_name": "Q",
                "model_id": model_id, **extra}

    def test_the_store_returns_only_the_selected_models_newest_set(self):
        qwen_set = flashcard_store.list_flashcards(self.owner, DOC, model_id=QWEN)[0]["set_id"]
        save_model_cards(self.owner, GEMMA)   # newer than Qwen's set
        self.assertEqual(len(flashcard_store.list_flashcards(self.owner, DOC)), 6)   # unscoped: newest of any model
        self.assertEqual(len(flashcard_store.list_flashcards(self.owner, DOC, model_id=QWEN)), 10)
        self.assertEqual(len(flashcard_store.list_flashcards(self.owner, DOC, model_id=GEMMA)), 6)
        self.assertEqual(flashcard_store.list_flashcards(self.owner, DOC, model_id="qwen3-8b"), [])
        # A set id of another model is refused, never served as this model's flashcards.
        self.assertEqual(flashcard_store.list_flashcards(self.owner, DOC, set_id=qwen_set, model_id=GEMMA), [])
        self.assertEqual(len(flashcard_store.list_flashcards(self.owner, DOC, set_id=qwen_set, model_id=QWEN)), 10)
        self.assertEqual(flashcard_store.count_latest_flashcards(self.owner, QWEN), {DOC: 10})
        self.assertEqual(flashcard_store.count_latest_flashcards(self.owner, GEMMA), {DOC: 6})
        self.assertEqual(flashcard_store.count_latest_flashcards(self.owner, "qwen3-8b"), {})

    def test_a_gemma_quiz_requires_gemma_flashcards_even_when_qwen_has_some(self):
        with patch("backend.api.quiz_generation.generate_quiz", side_effect=AssertionError("must not generate")), \
             patch("backend.api.quiz_generation.prepare_generation_model"):
            response = self.client.post("/api/quiz/generate", json=self.generate_body(GEMMA))
            regenerate = self.client.post(f"/api/quiz/{DOC}/regenerate",
                                          json={"assessment_scope": "document", "difficulty": "easy", "model_id": GEMMA})
        self.assertEqual(response.status_code, 409)
        self.assertIn("Create Flashcards first with Gemma 3 12B", response.json()["detail"])
        self.assertEqual(regenerate.status_code, 409)

    def test_each_model_generates_from_its_own_flashcards(self):
        save_model_cards(self.owner, GEMMA)
        for model_id in (QWEN, GEMMA):
            with self.subTest(model_id=model_id), \
                 patch("backend.api.quiz_generation.generate_quiz", return_value=quiz_result(model_id)) as generate, \
                 patch("backend.api.quiz_generation.prepare_generation_model"):
                response = self.client.post("/api/quiz/generate", json=self.generate_body(model_id))
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(generate.call_args.kwargs["flashcard_model_id"], model_id)
                self.assertEqual(generate.call_args.kwargs["model_id"], model_registry.resolve_generation_model(model_id))

    def test_an_unknown_model_is_still_a_400_not_a_flashcard_prompt(self):
        with patch("backend.api.quiz_generation.generate_quiz", side_effect=AssertionError("must not generate")):
            response = self.client.post("/api/quiz/generate", json=self.generate_body("not-a-model"))
        self.assertEqual(response.status_code, 400)

    def test_quiz_statuses_report_the_selected_models_flashcards(self):
        def count(query=""):
            rows = self.client.get(f"/api/quizzes{query}").json()
            return next(row["flashcard_count"] for row in rows if row["document_id"] == DOC)

        self.assertEqual(count(), 10)                       # default model (Qwen)
        self.assertEqual(count(f"?model_id={QWEN}"), 10)
        self.assertEqual(count(f"?model_id={GEMMA}"), 0)    # Qwen's cards never unlock a Gemma quiz
        save_model_cards(self.owner, GEMMA)
        self.assertEqual(count(f"?model_id={GEMMA}"), 6)
        self.assertEqual(count(f"?model_id={QWEN}"), 10)    # Gemma's newer set never hides Qwen's

    def test_practice_quizzes_use_only_the_selected_models_flashcards(self):
        qwen_set = flashcard_store.list_flashcards(self.owner, DOC, model_id=QWEN)[0]["set_id"]
        practice = f"/api/flashcards/{DOC}/practice-quiz"
        self.assertEqual(self.client.post(practice, json={"model_id": GEMMA}).status_code, 409)
        self.assertEqual(self.client.post(practice, json={"model_id": GEMMA, "set_id": qwen_set}).status_code, 409)
        save_model_cards(self.owner, GEMMA)
        gemma = self.client.post(practice, json={"model_id": GEMMA})
        self.assertEqual(gemma.status_code, 200, gemma.text)
        qwen = self.client.post(practice, json={"model_id": QWEN})   # Gemma's newer set is not Qwen's
        self.assertEqual(qwen.status_code, 200, qwen.text)
        self.assertNotEqual(gemma.json()["assessment_plan"]["flashcard_set_id"], qwen.json()["assessment_plan"]["flashcard_set_id"])
        self.assertEqual(qwen.json()["assessment_plan"]["flashcard_set_id"], qwen_set)

    def test_quiz_flashcards_resolves_the_generating_models_own_cards(self):
        save_model_cards(self.owner, GEMMA)
        qwen_runtime = model_registry.resolve_generation_model(QWEN)
        gemma_runtime = model_registry.resolve_generation_model(GEMMA)
        self.assertEqual(len(quiz_service.quiz_flashcards(self.owner, DOC, gemma_runtime, GEMMA)), 6)
        self.assertEqual(len(quiz_service.quiz_flashcards(self.owner, DOC, qwen_runtime, QWEN)), 10)
        # Without an explicit id the generating model's own flashcards are used.
        self.assertEqual(len(quiz_service.quiz_flashcards(self.owner, DOC, qwen_runtime, None)), 10)
        self.assertEqual(len(quiz_service.quiz_flashcards(self.owner, DOC, gemma_runtime, None)), 6)
        # An unregistered runtime model gets none rather than another model's.
        self.assertEqual(quiz_service.quiz_flashcards(self.owner, DOC, "local/unknown:1b", None), [])
        # Only the admin benchmark opts into one shared set (the newest of any model).
        self.assertEqual(len(quiz_service.quiz_flashcards(self.owner, DOC, qwen_runtime, quiz_service.SHARED_FLASHCARD_SET)), 6)

    def test_generate_quiz_reads_flashcards_for_the_requested_model(self):
        from quiz_fixtures import make_chunks

        class Stop(Exception):
            pass

        for flashcard_model, expected in ((GEMMA, GEMMA), (None, QWEN)):
            with self.subTest(flashcard_model=flashcard_model), \
                 patch.object(quiz_service, "usable_flashcards", side_effect=Stop) as usable, \
                 self.assertRaises(Stop):
                quiz_service._generate_quiz_from_units(
                    document={"id": DOC, "title": "Notes"}, chunks=make_chunks(12, 2), difficulty="easy",
                    owner_id=self.owner, model_id=model_registry.resolve_generation_model(QWEN), regenerate=True,
                    flashcard_model_id=flashcard_model)
            usable.assert_called_once_with(self.owner, DOC, expected)


class SavedQuizModelReuseTests(unittest.TestCase):
    def test_a_saved_quiz_is_reused_only_by_the_model_that_made_it(self):
        qwen_runtime = "hf.co/bartowski/Qwen2.5-7B-Instruct-GGUF:Q4_K_M"
        saved = {"generation_model": quiz_service.describe_generation_model(qwen_runtime)}
        self.assertTrue(quiz_service._saved_quiz_uses_model(saved, qwen_runtime))
        self.assertFalse(quiz_service._saved_quiz_uses_model(saved, "gemma3:12b-it-q4_K_M"))
        self.assertFalse(quiz_service._saved_quiz_uses_model({"assessment_plan": {}}, qwen_runtime))   # unknown model

    def test_the_admin_benchmark_keeps_one_shared_flashcard_set(self):
        from pathlib import Path
        source = (Path(__file__).parents[1] / "backend" / "model_benchmark_service.py").read_text(encoding="utf-8")
        self.assertIn("flashcard_model_id=SHARED_FLASHCARD_SET", source)


if __name__ == "__main__":
    unittest.main()
