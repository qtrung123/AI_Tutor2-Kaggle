"""Flashcard language quality: one study language per card and per set (Auto/English/Vietnamese), no
translation pairs, preserved whitespace, rejected whitespace-corrupted text, per-language caching, and the
context window of a generation call."""

import unittest
from pathlib import Path

from backend import flashcard_service, flashcard_store
from frontend_source import frontend_script_text
from flashcard_fixtures import DOCUMENT_ID, MODEL_ID, RUNTIME_MODEL, FlashcardStoreTestCase, ScriptedLlm, page_chunks

BILINGUAL_PAGES = [("heaps", "", "a1",
                    "eCos bitmap scheduling is most efficient when only a small number of threads are active. "
                    "Bộ lập lịch bitmap của eCos hiệu quả nhất khi chỉ có một số lượng nhỏ luồng đang hoạt động. "
                    "Bộ nhớ đệm được sử dụng lại khi dữ liệu được truy cập lặp đi lặp lại nhiều lần.")]
EN_QA = ("When is eCos bitmap scheduling most efficient?", "When only a small number of threads are active.")
VI_QA = ("Bộ lập lịch bitmap của eCos hiệu quả nhất khi nào?", "Khi chỉ có một số lượng nhỏ luồng đang hoạt động.")
VI_QA_2 = ("Khi nào bộ nhớ đệm được sử dụng lại?", "Khi dữ liệu được truy cập lặp đi lặp lại nhiều lần.")
# The reported bug: an English source sentence copied to Front, its Vietnamese translation copied to
# Back -- a translation, not a real question/answer relationship.
BAD_TRANSLATION = ("eCos scheduler supports bitmap scheduling for small numbers of active threads.",
                   "Bộ lập lịch bitmap: Hiệu quả đối với một số lượng nhỏ luồng đang hoạt động.")
# The reported corruption bug: identical content with all inter-word whitespace lost.
CORRUPTED_BACK = "Bộlậplịchbitmap:Hiệuquảđốivớimộtsốlượngnhỏluồngđanghoạtđộng."


def qa(*cards):
    return "\n\n".join(f"Q: {front}\nA: {back}" for front, back in cards)


class FlashcardBilingualQualityTests(FlashcardStoreTestCase):
    def generate(self, replies=(), language=None, **kwargs):
        # Two cards asked for: a reply with one valid card is accepted without a second call.
        return super().generate(replies, chunk_source=page_chunks(BILINGUAL_PAGES), language=language, target=2, **kwargs)

    def fronts(self, result):
        return [card["front"] for card in result["cards"]]

    def test_bilingual_source_does_not_create_english_front_vietnamese_back(self):
        result = self.generate([qa(BAD_TRANSLATION, EN_QA)])
        pairs = [(card["front"], card["back"]) for card in result["cards"]]
        self.assertNotIn(BAD_TRANSLATION, pairs)
        self.assertIn(EN_QA, pairs)

    def test_english_mode_produces_english_front_and_back(self):
        result = self.generate([qa(EN_QA, VI_QA)], language="english")
        self.assertEqual(self.fronts(result), [EN_QA[0]])
        self.assertEqual(result["flashcard_language"], "english")
        self.assertIn("in English only", ScriptedLlm.prompts[0])

    def test_vietnamese_mode_produces_vietnamese_front_and_back(self):
        result = self.generate([qa(EN_QA, VI_QA)], language="vietnamese")
        self.assertEqual(self.fronts(result), [VI_QA[0]])
        self.assertEqual(result["flashcard_language"], "vietnamese")
        self.assertIn("in Vietnamese only", ScriptedLlm.prompts[0])

    def test_auto_mode_selects_one_consistent_language_for_the_set(self):
        result = self.generate([qa(VI_QA, VI_QA_2, EN_QA)])
        self.assertEqual(set(self.fronts(result)), {VI_QA[0], VI_QA_2[0]})
        self.assertEqual(result["flashcard_language"], "auto")
        self.assertEqual(result["metrics"]["rejected"]["language"], 1)

    def test_translation_pair_is_rejected_not_persisted_as_a_qa_pair(self):
        reversed_pair = (VI_QA[1], EN_QA[1])
        result = self.generate([qa(BAD_TRANSLATION, reversed_pair, EN_QA)])
        self.assertEqual(self.fronts(result), [EN_QA[0]])

    def test_whitespace_between_vietnamese_words_is_preserved(self):
        spaced_back = "Khi  chỉ có\nmột số lượng nhỏ luồng đang hoạt động."
        result = self.generate([qa((VI_QA[0], spaced_back))], language="vietnamese")
        self.assertEqual(result["cards"][0]["back"], "Khi chỉ có một số lượng nhỏ luồng đang hoạt động.")

    def test_corrupted_no_whitespace_card_is_rejected_and_set_recovers_via_retry(self):
        corrupted = ("What does the bitmap scheduler optimize for?", CORRUPTED_BACK)
        result = self.generate([qa(corrupted), qa(EN_QA)])
        self.assertEqual(result["llm_calls"], 2)
        self.assertEqual(self.fronts(result), [EN_QA[0]])

    def test_corrupted_card_mixed_with_valid_card_only_valid_one_kept(self):
        corrupted = ("What does the bitmap scheduler optimize for?", CORRUPTED_BACK)
        result = self.generate([qa(corrupted, EN_QA)])
        self.assertEqual((result["llm_calls"], self.fronts(result)), (1, [EN_QA[0]]))

    def test_old_v1_cache_is_not_reused(self):
        legacy_identity = {
            "owner_id": self.owner, "document_id": DOCUMENT_ID, "document_hash": "hash-1",
            "topic_schema_version": 2, "flashcard_version": "grounded_flashcards_v1",
            "model_id": MODEL_ID, "runtime_model": RUNTIME_MODEL, "topic_ids": ["arrays", "heaps"],
            "flashcard_language": "auto",
        }
        flashcard_store.save_flashcards(legacy_identity, [{
            "topic_id": "heaps", "topic_name": "Binary Heaps", "subtopic_id": None, "subtopic_name": None,
            "front": "Legacy front", "back": CORRUPTED_BACK, "source_chunk_ids": ["a1"],
        }])
        self.assertNotIn("grounded_flashcards_v1", flashcard_service.ACCEPTED_FLASHCARD_VERSIONS)
        result = self.generate([qa(EN_QA)])
        self.assertFalse(result["cache_hit"])
        self.assertEqual(self.fronts(result), [EN_QA[0]])

    def test_cache_distinguishes_requested_language(self):
        english_result = self.generate([qa(EN_QA)], language="english")
        vietnamese_result = self.generate([qa(VI_QA)], language="vietnamese")
        self.assertFalse(english_result["cache_hit"] or vietnamese_result["cache_hit"])
        self.assertNotEqual(english_result["set_id"], vietnamese_result["set_id"])
        repeat_english = self.cached(language="english")
        self.assertTrue(repeat_english["cache_hit"])
        self.assertEqual(self.fronts(repeat_english), [EN_QA[0]])


class FlashcardContextWindowTests(FlashcardStoreTestCase):
    def test_every_attempt_sets_a_context_window_larger_than_ollamas_4096_default(self):
        self.generate([RuntimeError("token repeat limit reached")])
        self.assertEqual(len(ScriptedLlm.options), 2)
        for options in ScriptedLlm.options:
            self.assertGreater(options["num_ctx"], 4096)
            self.assertIn(options["num_ctx"], flashcard_service._NUM_CTX_TIERS)
            self.assertEqual(options["num_predict"], flashcard_service.FLASHCARD_OUTPUT_TOKENS)

    def test_context_window_grows_with_a_large_document_prompt(self):
        self.assertEqual(flashcard_service._num_ctx_for("x" * 9000), 16384)
        self.assertEqual(flashcard_service._num_ctx_for("x" * 40000), 32768)
        self.assertEqual(flashcard_service._num_ctx_for("x" * 400000), 32768)  # capped at the Summary tier
        # A full Summary-sized part plus the instructions and the reply fits the largest window.
        prompt = flashcard_service._prompt("d", "x" * flashcard_service.SUMMARY_PART_CHARS, 1, 2, 10, "auto")
        self.assertLessEqual(len(prompt) // 2 + flashcard_service.FLASHCARD_OUTPUT_TOKENS, 32768)


class FlashcardLayoutCssTests(unittest.TestCase):
    def test_flashcard_copy_and_card_have_defensive_wrap_css(self):
        css = Path("frontend/styles.css").read_text(encoding="utf-8")
        copy_start = css.index(".flashcard-copy{")
        copy_rule = css[copy_start:copy_start + 400]
        self.assertIn("overflow-wrap:anywhere", copy_rule)
        self.assertIn("word-break:break-word", copy_rule)
        self.assertIn("min-width:0", copy_rule)
        card_start = css.index(".flashcard{")
        card_rule = css[card_start:card_start + 400]
        self.assertIn("max-width:100%", card_rule)
        self.assertIn("min-width:0", card_rule)


class FlashcardFrontendWiringTests(unittest.TestCase):
    def test_shuffle_manage_cards_and_language_select_remain_wired(self):
        script = frontend_script_text()
        self.assertIn('document.getElementById("shuffle-flashcards")?.addEventListener("click"', script)
        self.assertIn(
            'document.getElementById("manage-flashcards")?.addEventListener("click", openFlashcardManager)',
            script,
        )
        self.assertIn("flashcard-language-select", script)
        self.assertIn('flashcardLanguageSelect?.addEventListener("change"', script)


if __name__ == "__main__":
    unittest.main()
