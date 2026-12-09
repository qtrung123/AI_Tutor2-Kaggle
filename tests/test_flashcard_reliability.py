"""Flashcard generation reliability across models: repeat-limit aborts, malformed or cut-off output, a
bounded retry (at most one extra call per part, never a loop), no silent model fallback, unchanged cache
behavior and a capped card count."""

import unittest

import ollama

from backend import flashcard_service, flashcard_store
from flashcard_fixtures import DOCUMENT_ID, GOOD_REPLY, GOOD_REPLY_CARDS, FlashcardStoreTestCase, Response, ScriptedLlm

ATTEMPTS = len(flashcard_service._ATTEMPT_OPTIONS)


def repeat_limit():
    return ollama.ResponseError("prediction aborted, token repeat limit reached")


class FlashcardReliabilityTests(FlashcardStoreTestCase):
    def test_repeat_limit_failure_then_retry_succeeds(self):
        result = self.generate([repeat_limit(), GOOD_REPLY], model_id="gemma3-12b", runtime_model="gemma3-runtime")
        self.assertEqual((result["llm_calls"], len(result["cards"])), (2, GOOD_REPLY_CARDS))
        self.assertFalse(result["cache_hit"])

    def test_retry_exhausts_safely_without_crashing_or_looping_forever(self):
        with self.assertRaises(flashcard_service.FlashcardGenerationError) as raised:
            self.generate([repeat_limit()] * 5)
        self.assertEqual(len(ScriptedLlm.prompts), ATTEMPTS)   # bounded: never more calls than attempts
        self.assertEqual(ATTEMPTS, 2)
        self.assertEqual(raised.exception.safe_message, flashcard_service.FlashcardGenerationError.SAFE_MESSAGE)
        self.assertIn("token repeat limit reached", raised.exception.technical_message)
        self.assertEqual(raised.exception.reason, "no_valid_cards")
        self.assertEqual(flashcard_store.list_flashcards(self.owner, DOCUMENT_ID), [])   # nothing saved

    def test_malformed_model_output_triggers_retry_and_recovers(self):
        result = self.generate(["not a card at all, just garbage text", GOOD_REPLY])
        self.assertEqual((result["llm_calls"], len(result["cards"])), (2, GOOD_REPLY_CARDS))

    def test_malformed_output_exhausts_safely(self):
        with self.assertRaises(flashcard_service.FlashcardGenerationError):
            self.generate(['{"topics": []}', "garbage two", "never asked"])
        self.assertEqual(len(ScriptedLlm.prompts), ATTEMPTS)

    def test_too_few_valid_cards_get_one_more_try_and_the_better_reply_wins(self):
        one_card = "Q: What property holds in a min-heap?\nA: Every parent is smaller than or equal to its children."
        result = self.generate([one_card, GOOD_REPLY])
        self.assertEqual((result["llm_calls"], len(result["cards"])), (2, GOOD_REPLY_CARDS))
        kept = self.generate([one_card, "garbage"], regenerate=True)
        self.assertEqual(len(kept["cards"]), 1)   # the first reply was better: it is kept, not discarded

    def test_a_good_first_reply_needs_no_second_call(self):
        self.generate([GOOD_REPLY])
        self.assertEqual(len(ScriptedLlm.prompts), 1)

    def test_cut_off_reply_keeps_complete_cards_only(self):
        result = self.generate([Response(GOOD_REPLY + "\nQ: What does extract-min do?\nA: It swaps the root", "length")])
        self.assertEqual((result["llm_calls"], len(result["cards"])), (1, GOOD_REPLY_CARDS))
        self.assertNotIn("What does extract-min do?", [card["front"] for card in result["cards"]])

    def test_selected_model_is_preserved_across_retries_with_no_silent_fallback(self):
        self.generate([repeat_limit(), GOOD_REPLY], model_id="gemma3-12b", runtime_model="gemma3:12b-it-q4_K_M")
        self.assertEqual(len(ScriptedLlm.options), 2)
        for options in ScriptedLlm.options:
            self.assertEqual(options["model"], "gemma3:12b-it-q4_K_M")
            self.assertEqual(options["num_ctx"], ScriptedLlm.options[0]["num_ctx"])   # no reload between attempts

    def test_retry_sampling_options_change_between_attempts(self):
        self.generate([repeat_limit(), GOOD_REPLY])
        first, second = ScriptedLlm.options
        self.assertNotEqual((first.get("temperature"), first.get("repeat_penalty")),
                            (second.get("temperature"), second.get("repeat_penalty")))

    def test_cache_behavior_unchanged_after_a_retry_recovered_generation(self):
        first = self.generate([repeat_limit(), GOOD_REPLY])
        cached = self.cached()
        self.assertTrue(cached["cache_hit"])
        self.assertEqual(cached["llm_calls"], 0)
        self.assertEqual([card["front"] for card in cached["cards"]], [card["front"] for card in first["cards"]])


if __name__ == "__main__":
    unittest.main()
