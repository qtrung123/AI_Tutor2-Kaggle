"""Create Quiz requests that outlive the proxy in front of them (Cloudflare ends a proxied request after
~100 s with HTTP 524; nginx after 600 s) while the backend keeps generating and saves the quiz.

The POST /api/quiz/generate route records each click's outcome under its client_request_id, a repeated
POST never generates a second quiz, and GET /api/quiz/generation/{id} lets the frontend recover the
result of a lost response. The generation itself (generate_quiz) is mocked."""

import threading
import unittest
from unittest.mock import patch

from fastapi import HTTPException

from backend.api import quiz_generation as api
from backend.quiz_service import QuizGenerationError

USER = {"id": "user-1"}
OTHER_USER = {"id": "user-2"}


def quiz_result(model_id="qwen-2.5-7b", questions=28):
    return {
        "document_id": "lecture.pdf", "quiz_id": "quiz-1", "document_hash": "h", "title": "Midterm",
        "question_count": questions, "requested_count": None, "actual_count": questions, "status": "complete",
        "difficulty": "medium", "topic_id": "document", "topic_name": "", "assessment_scope": "document",
        "assessment_plan": {}, "generation_model": {"model_id": model_id, "name": model_id, "quantization": "Q4_K_M"},
        "created_at": "2026-12-18T00:00:00Z",
        "questions": [{"id": index + 1, "question": f"Q{index + 1}", "options": ["A. a", "B. b"], "correct_answer": "A",
                       "topic_id": "document", "difficulty": "medium", "explanation": "e", "source_chunk_ids": []}
                      for index in range(questions)],
    }


def request(client_request_id="click-0001", model_id="qwen-2.5-7b"):
    return api.QuizGenerateRequest(document_id="lecture.pdf", difficulty="medium", quiz_name="Midterm",
                                   model_id=model_id, regenerate=True, client_request_id=client_request_id)


class GenerationTrackingTests(unittest.TestCase):
    def setUp(self):
        api._generations.clear()
        self.addCleanup(api._generations.clear)
        patches = [patch.object(api, "usable_flashcards", return_value=[{"flashcard_id": "f1"}]),
                   patch.object(api, "prepare_generation_model"),
                   patch.object(api, "resolve_generation_model", side_effect=lambda model_id: f"runtime:{model_id}")]
        for item in patches:
            item.start()
            self.addCleanup(item.stop)

    def test_a_completed_generation_is_recorded_and_a_repeated_post_never_generates_again(self):
        with patch.object(api, "generate_quiz", return_value=quiz_result()) as generate:
            first = api.quiz_generate(request(), current_user=USER)
            # The browser's response was lost (524): the same click is asked again.
            repeated = api.quiz_generate(request(), current_user=USER)
        self.assertEqual(generate.call_count, 1)   # one quiz, never a duplicate
        self.assertEqual(repeated.model_dump(), first.model_dump())
        status = api.quiz_generation_status("click-0001", current_user=USER)
        self.assertEqual(status["status"], "completed")
        self.assertEqual(status["quiz"]["quiz_id"], "quiz-1")
        self.assertEqual(status["quiz"]["actual_count"], 28)

    def test_while_it_runs_the_status_is_running_and_a_repeated_post_gets_409_in_progress(self):
        started, release = threading.Event(), threading.Event()

        def slow_generate(**kwargs):
            started.set()
            release.wait(10)
            return quiz_result()

        with patch.object(api, "generate_quiz", side_effect=slow_generate) as generate:
            worker = threading.Thread(target=api.quiz_generate, args=(request(),), kwargs={"current_user": USER})
            worker.start()
            self.assertTrue(started.wait(10))
            self.assertEqual(api.quiz_generation_status("click-0001", current_user=USER)["status"], "running")
            with self.assertRaises(HTTPException) as caught:
                api.quiz_generate(request(), current_user=USER)
            release.set()
            worker.join(10)
        self.assertEqual(caught.exception.status_code, 409)
        self.assertEqual(caught.exception.detail["code"], api.GENERATION_IN_PROGRESS)
        self.assertEqual(generate.call_count, 1)
        self.assertEqual(api.quiz_generation_status("click-0001", current_user=USER)["status"], "completed")

    def test_a_genuine_failure_keeps_its_status_and_message(self):
        error = QuizGenerationError("Not enough grounded questions.", stage="validation", valid_questions=3, target_questions=20)
        with patch.object(api, "generate_quiz", side_effect=error):
            with self.assertRaises(HTTPException) as caught:
                api.quiz_generate(request(), current_user=USER)
        self.assertEqual(caught.exception.status_code, 422)
        status = api.quiz_generation_status("click-0001", current_user=USER)
        self.assertEqual(status["status"], "failed")
        self.assertEqual(status["status_code"], 422)
        self.assertEqual(status["detail"], error.detail)   # the same structured detail the POST returns
        # Asking again replays the same failure instead of generating.
        with patch.object(api, "generate_quiz") as generate, self.assertRaises(HTTPException) as again:
            api.quiz_generate(request(), current_user=USER)
        generate.assert_not_called()
        self.assertEqual(again.exception.status_code, 422)

    def test_an_unexpected_error_is_recorded_as_the_same_500_the_post_returns(self):
        with patch.object(api, "generate_quiz", side_effect=RuntimeError("ollama crashed")):
            with self.assertRaises(HTTPException) as caught:
                api.quiz_generate(request(), current_user=USER)
        self.assertEqual(caught.exception.status_code, 500)
        status = api.quiz_generation_status("click-0001", current_user=USER)
        self.assertEqual((status["status"], status["status_code"]), ("failed", 500))
        self.assertIn("ollama crashed", status["detail"])

    def test_each_click_and_each_user_is_separate(self):
        with patch.object(api, "generate_quiz", return_value=quiz_result()) as generate:
            api.quiz_generate(request("click-0001"), current_user=USER)
            api.quiz_generate(request("click-0002"), current_user=USER)   # a new click is a new quiz
        self.assertEqual(generate.call_count, 2)
        # Another user never sees (or replays) this user's generation.
        self.assertEqual(api.quiz_generation_status("click-0001", current_user=OTHER_USER)["status"], "unknown")
        self.assertEqual(api.quiz_generation_status("never-sent", current_user=USER)["status"], "unknown")

    def test_qwen_and_gemma_are_tracked_the_same_way_with_their_own_model(self):
        for click, model_id in (("click-qwen", "qwen-2.5-7b"), ("click-gemma", "gemma3-12b")):
            with patch.object(api, "generate_quiz", return_value=quiz_result(model_id)) as generate:
                api.quiz_generate(request(click, model_id), current_user=USER)
            self.assertEqual(generate.call_args.kwargs["model_id"], f"runtime:{model_id}")   # never swapped
            status = api.quiz_generation_status(click, current_user=USER)
            self.assertEqual(status["quiz"]["generation_model"]["model_id"], model_id)

    def test_without_a_client_request_id_the_route_behaves_as_before(self):
        with patch.object(api, "generate_quiz", return_value=quiz_result()) as generate:
            api.quiz_generate(request(None), current_user=USER)
            api.quiz_generate(request(None), current_user=USER)
        self.assertEqual(generate.call_count, 2)
        self.assertEqual(api._generations, {})

    def test_finished_outcomes_expire_but_running_ones_never_do(self):
        with patch.object(api, "generate_quiz", return_value=quiz_result()):
            api.quiz_generate(request("click-done"), current_user=USER)
        api._claim_generation("user-1", "click-running")
        later = api.time.time() + api.GENERATION_TRACKING_TTL_S + 1
        with patch.object(api.time, "time", return_value=later):
            self.assertEqual(api.quiz_generation_status("click-done", current_user=USER)["status"], "unknown")
            self.assertEqual(api.quiz_generation_status("click-running", current_user=USER)["status"], "running")

    def test_the_client_request_id_is_validated(self):
        for bad in ("short", "has spaces in it", "x" * 65, "../../etc"):
            with self.subTest(bad=bad), self.assertRaises(Exception):
                request(bad)


if __name__ == "__main__":
    unittest.main()
