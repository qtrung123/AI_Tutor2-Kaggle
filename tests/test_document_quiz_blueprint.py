"""Whole-document quiz contract on the live Study Units path (requested count, single choice only)
and the frontend's quiz sizing (AI Auto or a custom total)."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from quiz_fixtures import candidates, make_chunks

from backend import quiz_service, quiz_store
from frontend_source import frontend_script_text
from test_quiz_model_ux import run_node


class SequencedOllama:
    """Fake ChatOllama whose response is computed on demand by the test via `respond`."""

    respond = None

    def __init__(self, **_kwargs):
        pass

    def stream(self, prompt):
        from types import SimpleNamespace
        response = self.invoke(prompt)
        yield SimpleNamespace(content=response.content, response_metadata=getattr(response, "response_metadata", {}))

    def invoke(self, prompt):
        from types import SimpleNamespace
        candidates = self.__class__.respond(prompt)
        return SimpleNamespace(content=json.dumps({"questions": candidates}), response_metadata={})


class GenerateQuizDocumentContractTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temp_dir.name) / "doc_blueprint.db"
        self.database_patch = patch.object(quiz_store, "DATABASE_PATH", self.database_path)
        self.database_patch.start()

    def tearDown(self):
        self.database_patch.stop()
        self.temp_dir.cleanup()

    def test_document_scope_respects_requested_count_and_is_all_single_choice(self):
        """Live Study Units path: document scope respects the requested question_count in ONE
        candidate-generation call -- no Planner, no per-topic quota (see _generate_quiz_from_units).
        Normal Quiz is single-choice only: no multiple_select call follows."""
        document = {"id": "doc.pdf", "title": "Doc", "hash": "hash"}
        document_chunks = make_chunks(15, facts_per_chunk=1)

        def respond(prompt):
            self.assertNotIn("multiple-select", prompt)
            return candidates(range(15))

        SequencedOllama.respond = respond
        with patch.object(quiz_service, "_document_lookup", return_value={"doc.pdf": document}), \
             patch.object(quiz_service, "get_document_chunks", return_value=document_chunks), \
             patch.object(quiz_service, "ChatOllama", SequencedOllama), \
             patch.object(quiz_service, "save_quiz_validation_event"):
            result = quiz_service.generate_quiz("doc.pdf", "easy", "document", question_count=12)

        self.assertEqual(result["question_count"], 12)
        self.assertEqual(result["assessment_plan"]["target_questions"], 12)
        self.assertEqual(result["assessment_plan"]["status"], "complete")
        self.assertEqual(result["assessment_plan"]["llm_calls"], 1)   # the candidate call only
        self.assertNotIn("multiple_select", result["assessment_plan"])
        self.assertGreater(result["assessment_plan"]["context_group_count"], 1)
        self.assertEqual(result["assessment_plan"]["type_distribution"], {"single_choice": 12})
        self.assertTrue(all(q["question_type"] == "single_choice" for q in result["questions"]))


class FrontendDocumentBlueprintTests(unittest.TestCase):
    def test_frontend_document_quiz_is_ai_auto_by_default_or_a_custom_total(self):
        # The fixed 12/15/18/20 sizes were replaced by AI Auto (null: the backend sizes the quiz)
        # or a Custom total clamped to the same 5-40 range the API enforces.
        script = frontend_script_text()
        self.assertNotIn("DOCUMENT_QUIZ_QUESTION_COUNT", script)
        self.assertNotIn("[12, 15, 18, 20]", script)
        self.assertIn("const QUIZ_CUSTOM_MIN_QUESTIONS = 5;", script)
        self.assertIn("const QUIZ_CUSTOM_MAX_QUESTIONS = 40;", script)
        self.assertIn('option.selected = value === "auto";', script)
        sizes = run_node(["selectedQuestionCount"], """
            var QUIZ_CUSTOM_MIN_QUESTIONS = 5, QUIZ_CUSTOM_MAX_QUESTIONS = 40;
            var quizQuestionCountSelect = { value: "auto" }, quizQuestionCountInput = { value: "20" };
        """, """
            const out = { auto: selectedQuestionCount() };
            quizQuestionCountSelect.value = ""; out.unset = selectedQuestionCount();
            quizQuestionCountSelect.value = "custom";
            for (const value of ["12", "5", "40", "4", "41", "17.6", "not a number"]) {
              quizQuestionCountInput.value = value; out[value] = selectedQuestionCount();
            }
            return out;
        """)
        self.assertEqual(sizes, {"auto": None, "unset": None, "12": 12, "5": 5, "40": 40, "4": 5, "41": 40,
                                 "17.6": 18, "not a number": 5})
        self.assertNotIn("quizQuestionCountField.hidden = !topicMode;", script)
        self.assertIn("function documentQuizTypeBreakdown(quiz)", script)
        self.assertIn('`${quizName} · ${quiz.questions.length} questions · ${parts.join(" · ")}`', script)
        self.assertIn("Multiple Choice", script)
        # Delete/Regenerate/Retake actions must remain available (Delete for both quizzes and practice).
        self.assertIn('[callbacks.practice ? "Delete Practice" : "Delete Quiz", "text-button danger-button", callbacks.remove]',
                      script)
        self.assertIn("regenerate: regenerateAssessmentQuiz", script)
        self.assertIn("retake: resetAssessmentQuiz", script)
        self.assertIn('id="delete-quiz-button"', (Path("frontend") / "index.html").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
