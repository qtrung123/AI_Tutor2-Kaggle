import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from quiz_fixtures import candidates, make_chunks, spread_facts

from backend import quiz_attempt_service, quiz_store, quiz_units
from backend.api.quiz_generation import QuizGenerateRequest, QuizRegenerateRequest
from backend import quiz_service
from frontend_source import frontend_script_text


class _FakeV3BatchModel:
    """Minimal ChatOllama stand-in for Quiz Generation V3 (no Planner) tests -- mirrors the
    FakeBatchModel recipe already proven in tests/test_quiz_v2.py."""
    payloads = []

    def __init__(self, **_kwargs):
        pass

    def stream(self, prompt):
        response = self.invoke(prompt)
        yield SimpleNamespace(content=response.content, response_metadata=getattr(response, "response_metadata", {}))

    def invoke(self, _prompt):
        return SimpleNamespace(content=json.dumps(self.__class__.payloads.pop(0)), response_metadata={})


def answer(question_id: int, concept_id: str, capacity: int, correct: bool = True) -> dict:
    return {
        "question_id": question_id,
        "selected_answer": "A" if correct else "B",
        "correct_answer": "A",
        "is_correct": correct,
        "question_difficulty": "easy",
        "validation_outcome": "accepted",
        "topic_id": "topic_001",
        "topic_name": "Topic",
        "concept_id": concept_id,
        "assessment_capacity": capacity,
        "evidence_requirement_version": "concept_coverage_v1",
    }


class AdaptiveAssessmentTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temp_dir.name) / "phase35.db"
        self.database_patch = patch.object(quiz_store, "DATABASE_PATH", self.database_path)
        self.database_patch.start()

    def tearDown(self):
        self.database_patch.stop()
        self.temp_dir.cleanup()

    def test_assessment_plan_and_question_concepts_are_persisted(self):
        quiz = {
            "quiz_id": "adaptive-quiz", "document_id": "doc.pdf", "title": "Doc",
            "difficulty": "easy", "topic_id": "document", "topic_name": "Entire document",
            "assessment_scope": "document",
            "assessment_plan": {"planner_version": "assessment_capacity_v1"},
            "questions": [{
                "id": 1, "question": "What does this concept provide?",
                "options": ["A. One", "B. Two", "C. Three", "D. Four"], "correct_answer": "A",
                "topic_id": "topic_001", "topic_name": "Topic", "concept_id": "concept_001",
                "concept_name": "Concept", "assessment_capacity": 1, "difficulty": "easy",
                "explanation": "Supported.", "source_chunk_ids": ["hash_1"], "validation_outcome": "accepted",
            }],
        }
        quiz_store.save_quiz("doc.pdf", "easy", quiz)
        loaded = quiz_store.get_quiz("doc.pdf", "easy", "document")
        self.assertEqual(loaded["assessment_scope"], "document")
        self.assertEqual(loaded["assessment_plan"]["planner_version"], "assessment_capacity_v1")
        self.assertEqual(loaded["questions"][0]["concept_id"], "concept_001")

    def test_document_attempt_is_graded_without_topic_mastery(self):
        """Grading/completion happens once, explicitly, via submit_quiz_attempt -- autosaving
        answers through update_quiz_progress (the Quiz Player's Previous/Next/answer autosave) never
        grades or completes an attempt on its own (see update_quiz_progress's docstring)."""
        questions = []
        for index, topic_id in enumerate(("topic_a", "topic_b"), start=1):
            questions.append({
                "id": index, "question": f"Meaningful question {index} about the topic?",
                "options": ["A. Correct", "B. Wrong", "C. Other", "D. Another"],
                "correct_answer": "A", "topic_id": topic_id, "topic_name": topic_id,
                "concept_id": "concept_001", "concept_name": "Core concept",
                "assessment_capacity": 1, "difficulty": "easy", "explanation": "Supported.",
                "source_chunk_ids": [f"hash_{index}"], "validation_outcome": "accepted",
            })
        quiz_store.save_quiz("doc.pdf", "easy", {
            "quiz_id": "document-quiz", "document_id": "doc.pdf", "title": "Doc",
            "difficulty": "easy", "topic_id": "document", "topic_name": "Entire document",
            "assessment_scope": "document", "assessment_plan": {"planner_version": "assessment_capacity_v1"},
            "questions": questions,
        }, "student")
        completed = quiz_attempt_service.submit_quiz_attempt(
            "doc.pdf", "easy", "document", {"1": "A", "2": "A"}, student_id="student", quiz_id="document-quiz",
        )
        self.assertEqual((completed["score"], completed["total"]), (2, 2))
        self.assertNotIn("mastery_by_topic", completed)

    def test_document_generation_covers_multiple_regions_without_planner(self):
        """Live Study Units path: document-scope generation no longer plans per topic via the
        Planner -- coverage comes from deterministic study units over ordered document chunks
        (see build_study_units)."""
        document = {"id": "doc.pdf", "title": "Doc", "hash": "hash"}
        document_chunks = make_chunks(12, facts_per_chunk=2)
        generated = candidates(spread_facts(15))
        _FakeV3BatchModel.payloads = [{"questions": generated}]

        with patch.object(quiz_service, "_document_lookup", return_value={"doc.pdf": document}), \
             patch.object(quiz_service, "get_document_chunks", return_value=document_chunks), \
             patch.object(quiz_service, "ChatOllama", _FakeV3BatchModel), \
             patch.object(quiz_service, "save_quiz_validation_event"), \
             patch.object(quiz_service, "save_quiz", side_effect=lambda _d, _x, quiz, _owner: quiz):
            result = quiz_service.generate_quiz("doc.pdf", "easy", "document")

        self.assertEqual(result["question_count"], 12)
        self.assertEqual(result["assessment_plan"]["status"], "complete")
        self.assertEqual(result["assessment_plan"]["planner_version"], quiz_units.QUIZ_ENGINE_VERSION)
        self.assertGreater(result["assessment_plan"]["context_group_count"], 1)
        represented_chunks = {
            chunk_id for question in result["questions"] for chunk_id in question["source_chunk_ids"]
        }
        self.assertGreaterEqual(len(represented_chunks), 4)
        self.assertTrue(all(question["concept_id"] for question in result["questions"]))

    def test_request_models_and_frontend_support_allowed_question_counts(self):
        self.assertIn("question_count", QuizGenerateRequest.model_fields)
        self.assertIn("question_count", QuizRegenerateRequest.model_fields)
        self.assertIsNone(QuizGenerateRequest(   # None = AI Auto
            document_id="doc.pdf", assessment_scope="document", difficulty="easy", quiz_name="Sample Quiz",
        ).question_count)
        with self.assertRaises(ValueError):   # a quiz always covers the whole document
            QuizGenerateRequest(document_id="doc.pdf", assessment_scope="topic", difficulty="easy", quiz_name="Q")
        # The API still accepts a count (older pages); learner routes ignore it (always AI Auto), and
        # the page sends none.
        frontend = frontend_script_text()
        self.assertNotIn("quizQuestionCountSelect", frontend)
        self.assertNotIn('quiz-question-count-select', frontend)
        self.assertIn('quizCreateDialog?.classList.contains("open")', frontend)
        self.assertIn("!currentQuiz?.questions?.length && !createDialogOpen", frontend)

    def test_generation_uses_study_units_pipeline_and_only_the_document_scope(self):
        """Live Study Units path: generation dispatches to the _generate_quiz_from_units engine; any
        scope other than the whole document is rejected."""
        document = {"id": "doc.pdf", "title": "Doc", "hash": "hash"}
        with patch.object(quiz_service, "_document_lookup", return_value={"doc.pdf": document}), \
             patch.object(quiz_service, "get_document_chunks", return_value=[{"content": "x", "metadata": {}}]), \
             patch.object(quiz_service, "_generate_quiz_from_units", return_value={
                 "question_count": 10, "questions": [{"concept_id": f"concept_{index:03d}"} for index in range(1, 11)]
             }) as generator:
            result = quiz_service.generate_quiz("doc.pdf", "easy", "document")
            with self.assertRaises(ValueError):
                quiz_service.generate_quiz("doc.pdf", "easy", "topic")

        self.assertEqual(result["question_count"], 10)
        generator.assert_called_once()
        self.assertEqual(generator.call_args.kwargs["model_id"], quiz_service.CHAT_MODEL)
        self.assertNotIn("scope", generator.call_args.kwargs)

    def test_dashboard_empty_state_contains_no_invented_metrics(self):
        with patch.object(quiz_service, "list_indexed_documents", return_value=[]):
            dashboard = quiz_service.build_learning_dashboard("new-student")
        self.assertEqual(dashboard["metrics"], {"documents": 0, "answered_questions": 0})
        self.assertNotIn("mastery", dashboard)
        self.assertIsNone(dashboard["latest_attempt"])

    def test_dashboard_uses_real_attempts(self):
        document = {"id": "dashboard.pdf", "title": "Dashboard PDF", "chunks": 2}
        second_document = {"id": "second-dashboard.pdf", "title": "Second Dashboard PDF", "chunks": 1}
        results = [answer(1, "concept_001", 1, True), answer(2, "concept_001", 1, False)]
        quiz_store.save_quiz_progress("dashboard.pdf", "easy", {
            "quiz_id": "dashboard-quiz", "answers": {"1": "A", "2": "B"},
            "question_results": results, "score": 1, "answered": 2, "total": 2, "completed": True,
        }, "document", "dashboard-student")
        with patch.object(quiz_service, "list_indexed_documents", return_value=[document, second_document]):
            dashboard = quiz_service.build_learning_dashboard("dashboard-student")
        self.assertEqual(dashboard["metrics"], {"documents": 2, "answered_questions": 2})
        self.assertEqual([row["document_id"] for row in dashboard["materials"]], ["dashboard.pdf", "second-dashboard.pdf"])
        self.assertEqual((dashboard["latest_attempt"]["document_id"], dashboard["latest_attempt"]["score"]), ("dashboard.pdf", 1))
        self.assertNotIn("mastery", dashboard)

    def test_overview_markup_uses_real_dashboard_and_no_mastery_containers(self):
        root = Path(__file__).parents[1]
        markup = (root / "frontend" / "index.html").read_text(encoding="utf-8")
        script = frontend_script_text()
        for demo_text in (
            "Course average", "Spring semester", "Calculus II", "Database Systems",
            "Study streak", "Next deadline", "Progress Monitor Alert", "This week",
        ):
            self.assertNotIn(demo_text, markup)
        # Phase 6B: the hidden, invisibly-populated legacy dashboard containers are gone.
        for removed in ("overview-mastery-list", "continue-learning-list", "learning-status-title", "practice-mastery-list"):
            self.assertNotIn(f'id="{removed}"', markup)
        self.assertIn('id="overview-materials-list"', markup)
        self.assertIn('/api/dashboard', script)
        # Home is document-centric: no cross-document headline metrics.
        self.assertNotIn('id="overview-kpis"', markup)
        for removed in ('"Topics mastered"', '"Topics assessed"', '"Overall accuracy"'):
            self.assertNotIn(removed, script)
        for removed in ("session-mastery-list", "session-knowledge-gaps-list", "session-recommendations-list"):
            self.assertNotIn(removed, markup)
        for removed in ("mastery_level", "/api/knowledge-gaps", "/api/recommendations", "flashcard-topic-filter"):
            self.assertNotIn(removed, script)


if __name__ == "__main__":
    unittest.main()
