"""Task 7 UI simplification: no "change the model in the selector" instructions, no visible language
setting or label, no indexed chunk/passage counts in the document views -- while the model name, the
request language (the backend default for every model) and the generation flow stay unchanged."""

import unittest
from pathlib import Path

from backend import flashcard_service
from frontend_source import frontend_script_text

ROOT = Path(__file__).resolve().parents[1]


class UiSimplificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.script = frontend_script_text()
        cls.html = (ROOT / "frontend" / "index.html").read_text(encoding="utf-8")

    def test_no_model_selector_instructions(self):
        for text in ("Model selector above", "Study Session selector", "change it in the"):
            self.assertNotIn(text, self.script)

    def test_model_identification_is_kept(self):
        self.assertIn('<p class="generate-model-note">Model: <span class="generate-model-name"></span></p>', self.script)
        self.assertIn('<span class="quiz-sheet-model-label">Model</span>', self.script)

    def test_no_language_setting_or_label(self):
        for text in ("flashcard-language-select", "Flashcard language", "flashcards-empty-language",
                     "FLASHCARD_LANGUAGE_LABELS", "aiTutorFlashcardLanguage"):
            self.assertNotIn(text, self.script)

    def test_requests_use_the_backend_default_language_for_every_model(self):
        # Fixed value, never read from storage; the same for Qwen and Gemma (no per-model branch).
        self.assertIn('const flashcardLanguage = "auto";', self.script)
        self.assertEqual(flashcard_service.DEFAULT_FLASHCARD_LANGUAGE, "auto")
        auto_prompt = (ROOT / "prompts" / "flashcards" / "language_auto.txt").read_text(encoding="utf-8")
        self.assertIn("canonical language of this document", auto_prompt)

    def test_no_indexed_chunk_or_passage_counts(self):
        self.assertNotIn("indexed passage", self.script)
        self.assertNotIn("${source.chunks} chunks", self.script)
        self.assertNotIn("${documentItem.chunks} chunks", self.script)


if __name__ == "__main__":
    unittest.main()
