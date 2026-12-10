import unittest

from pydantic import ValidationError

from backend.api.quiz_generation import QuizGenerateRequest, QuizRegenerateRequest
from frontend_source import frontend_script_text


class QuizCountAndContentPolicyTests(unittest.TestCase):
    def test_ai_auto_by_default_or_a_custom_total_and_the_frontend_defaults_to_auto(self):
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
        frontend = frontend_script_text()
        self.assertIn('option.selected = value === "auto";', frontend)
        self.assertIn("const QUIZ_CUSTOM_MIN_QUESTIONS = 5;", frontend)
        self.assertIn("const QUIZ_CUSTOM_MAX_QUESTIONS = 40;", frontend)


if __name__ == "__main__":
    unittest.main()
