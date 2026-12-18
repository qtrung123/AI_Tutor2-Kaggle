import unittest

from pydantic import ValidationError

from backend.api.quiz_generation import QuizGenerateRequest, QuizRegenerateRequest
from frontend_source import frontend_script_text


class QuizCountAndContentPolicyTests(unittest.TestCase):
    def test_older_pages_count_is_still_validated_and_the_frontend_sends_none(self):
        for model in (QuizGenerateRequest, QuizRegenerateRequest):
            required = {"difficulty": "easy", "assessment_scope": "document"}
            if model is QuizGenerateRequest:
                required["document_id"] = "lecture.pdf"
                required["quiz_name"] = "Sample Quiz"
            self.assertIsNone(model(**required).question_count)
            for count in (5, 10, 16, 25, 40):
                self.assertEqual(model(**required, question_count=count).question_count, count)
            for count in (0, 4, 41):
                with self.assertRaises(ValidationError):
                    model(**required, question_count=count)
        # The learner routes ignore any count (always AI Auto); the page has no count control.
        frontend = frontend_script_text()
        self.assertNotIn("QUIZ_CUSTOM_MIN_QUESTIONS", frontend)
        self.assertNotIn('option.selected = value === "auto";', frontend)


if __name__ == "__main__":
    unittest.main()
