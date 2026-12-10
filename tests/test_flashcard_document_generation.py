"""Document-based Flashcards (FLASHCARD_VERSION v4): one set for the whole PDF from the Summary's text
pipeline, coverage of later sections, a plain-text Q/A reply and each card's source chunk.
Card validation and duplicates: test_flashcard_quality.py; retries: test_flashcard_reliability.py."""

import unittest
from unittest.mock import patch

from backend import flashcard_service, flashcard_store
from flashcard_fixtures import (
    DOCUMENT_ID, GOOD_REPLY_CARDS, MODEL_ID, PAGES, RUNTIME_MODEL, FlashcardStoreTestCase, ScriptedLlm,
    chunks, page_chunks,
)


class DocumentGenerationTests(FlashcardStoreTestCase):
    def test_one_call_reads_the_whole_cleaned_document_and_saves_one_sourced_set(self):
        result = self.generate()
        self.assertEqual((result["llm_calls"], len(ScriptedLlm.prompts)), (1, 1))
        prompt = ScriptedLlm.prompts[0]
        self.assertIn("It is the complete document.", prompt)
        for _chunk, text in PAGES:   # the later section is in the same single prompt
            self.assertIn(text, prompt)
        self.assertNotIn("TOPIC_ID", prompt)
        self.assertEqual(len(result["cards"]), GOOD_REPLY_CARDS)
        self.assertEqual(result["flashcard_version"], flashcard_service.FLASHCARD_VERSION)
        self.assertNotIn("topic_ids", result)
        self.assertEqual([card["source_chunk_ids"] for card in result["cards"]], [["c1"]] * 3 + [["c2"]] * 2)
        self.assertFalse(any(key.startswith(("topic", "subtopic")) for card in result["cards"] for key in card))
        self.assertEqual(ScriptedLlm.options[0]["num_ctx"], 16384)   # the Chat/Quiz window for a short document
        self.assertEqual(ScriptedLlm.options[0]["temperature"], 0)
        self.assertNotIn("format", ScriptedLlm.options[0])   # plain text, not constrained JSON

    def test_page_headers_and_footers_are_removed_like_in_the_summary(self):
        footer = "CS201 Data Structures - Lecture 2"
        pages = [(f"{chunk}_{index}", f"{footer}\n{text}") for index, (chunk, text) in enumerate(PAGES * 2)]
        result = self.generate(chunk_source=page_chunks(pages))
        self.assertEqual(ScriptedLlm.prompts[0].count(footer), 1)   # kept once, as the Summary does
        self.assertGreaterEqual(result["metrics"]["page_noise_lines_removed"], 3)

    def test_long_document_gets_one_call_per_part_with_balanced_targets(self):
        names = ("stack", "queue", "deque", "tree")
        pages = [(f"p{index}", f"Section {name}. The {name} structure keeps its {name} invariant after "
                  "every update. " * 30) for index, name in enumerate(names)]
        replies = [f"Q: Which invariant does the {name} structure keep?\nA: The {name} structure keeps its {name} "
                   "invariant after every update." for name in names]
        with patch.object(flashcard_service, "SUMMARY_PART_CHARS", 3000):
            result = self.generate(replies, chunk_source=page_chunks(pages))
        prompts = ScriptedLlm.prompts
        self.assertEqual(len(prompts), result["metrics"]["document_parts"])
        self.assertGreaterEqual(len(prompts), len(names))
        self.assertIn("Section tree.", prompts[-1])   # the end of the document is read, never truncated away
        self.assertNotIn("Section tree.", prompts[0])
        self.assertIn("part 1 of", prompts[0])
        self.assertIn("Questions already asked about earlier parts", prompts[1])
        self.assertIn("Which invariant does the stack structure keep?", prompts[1])
        self.assertEqual(len(result["cards"]), len(names))   # every section gets its card

    def test_parts_share_the_cards_by_length(self):
        targets = flashcard_service.part_targets(["x" * 24000, "x" * 24000, "x" * 12000])
        self.assertEqual(targets, [8, 8, 4])
        self.assertEqual(sum(flashcard_service.part_targets(["x" * 20000, "x" * 10000])), 20)

    def test_card_count_follows_document_length(self):
        self.assertEqual(flashcard_service.card_target(15000), 10)
        self.assertEqual(flashcard_service.card_target(24000), 16)
        self.assertEqual(flashcard_service.card_target(200000), 20)
        self.assertLess(flashcard_service.card_target(1600), 10)   # a tiny text cannot support ten good cards
        self.assertIn("Then write 14 to 20 flashcards", flashcard_service._prompt("d", "text", 1, 1, 20, "auto"))

    def test_a_part_without_cards_does_not_discard_the_other_parts(self):
        names = ("stack", "queue")
        pages = [(f"p{index}", f"Section {name}. The {name} structure keeps its {name} invariant. " * 40)
                 for index, name in enumerate(names)]   # two pages of ~2500 characters: two parts of 3000
        replies = ["Q: Which invariant does the stack structure keep?\nA: The stack structure keeps its stack invariant.",
                   "nothing usable", "still nothing"]
        with patch.object(flashcard_service, "SUMMARY_PART_CHARS", 3000):
            result = self.generate(replies, chunk_source=page_chunks(pages))
        self.assertEqual(len(result["cards"]), 1)
        self.assertEqual(result["metrics"]["parts_without_cards"], [2])

    def test_document_without_text_is_a_clear_error(self):
        with self.assertRaisesRegex(ValueError, "no indexed text"):
            self.generate(chunk_source=lambda _document_id, _owner_id: [])
        self.assertEqual(ScriptedLlm.prompts, [])


class SourceChunkTests(FlashcardStoreTestCase):
    def test_a_card_records_the_chunk_sharing_its_most_distinctive_words(self):
        index = flashcard_service.chunk_index(chunks(DOCUMENT_ID, self.owner))
        card = {"front": "What does sift-up cost in a binary heap?", "back": "Insert sifts up, which costs O(log n)."}
        self.assertEqual(flashcard_service.card_sources(card, index), ["c2"])

    def test_a_card_sharing_too_few_words_records_no_source(self):
        index = flashcard_service.chunk_index(chunks(DOCUMENT_ID, self.owner))
        self.assertEqual(flashcard_service.card_sources({"front": "Who wrote it?", "back": "Nobody."}, index), [])

    def test_a_set_is_cached_like_any_other(self):
        result = self.generate()
        self.assertEqual(self.cached()["set_id"], result["set_id"])
        self.assertEqual(self.cached(cache_only=True)["set_id"], result["set_id"])


class ReplyParsingTests(unittest.TestCase):
    def test_tolerates_markdown_labels_numbering_continuations_and_fences(self):
        reply = ("```\n## Heaps\n**Q:** What is a heap?\n**A:** A complete binary tree\nstored in an array.\n"
                 "Q2: A question without an answer?\n1. Question: Why is insert O(log n)?\n"
                 "Answer: Sift-up follows one path:\na) compare with the parent\nb) swap when smaller\n```")
        self.assertEqual(flashcard_service.parse_cards(reply), [
            {"front": "What is a heap?", "back": "A complete binary tree stored in an array."},
            {"front": "Why is insert O(log n)?",
             "back": "Sift-up follows one path: a) compare with the parent b) swap when smaller"},
        ])

    def test_malformed_reply_gives_no_cards(self):
        self.assertEqual(flashcard_service.parse_cards('{"topics": []}'), [])
        self.assertEqual(flashcard_service.parse_cards("A: an answer without a question"), [])
        self.assertEqual(flashcard_service.parse_cards(""), [])


class SavedSetTests(FlashcardStoreTestCase):
    def test_regenerate_replaces_the_set(self):
        first = self.generate()
        regenerated = self.generate(regenerate=True)
        self.assertNotEqual(regenerated["set_id"], first["set_id"])
        self.assertEqual(self.cached()["set_id"], regenerated["set_id"])
        info = flashcard_store.get_latest_flashcard_set_info(
            self.owner, DOCUMENT_ID, "hash-1", flashcard_service.FLASHCARD_VERSION)
        self.assertEqual((info["set_id"], info["card_count"]), (regenerated["set_id"], GOOD_REPLY_CARDS))

    def test_other_formats_are_not_served(self):
        identity = {"owner_id": self.owner, "document_id": DOCUMENT_ID, "document_hash": "hash-1",
                    "flashcard_version": "grounded_flashcards_v3", "model_id": MODEL_ID,
                    "runtime_model": RUNTIME_MODEL, "flashcard_language": "auto"}
        flashcard_store.save_flashcards(identity, [{"front": "Old question?", "back": "Old answer."}])
        self.assertEqual(self.cached(cache_only=True)["status"], "not_generated")


class PromptTests(unittest.TestCase):
    def test_prompt_states_the_quality_grounding_and_coverage_rules(self):
        prompt = flashcard_service._prompt("doc.pdf", "A heap is a tree.", 1, 1, 12, "english")
        for rule in ("Spread the cards over the whole text", "Ask one thing only", "Add no outside knowledge",
                     "worst case versus average or amortized case", "Never ask the same thing twice",
                     "Never calculate or invent a number", "Fewer good cards are better",
                     "Skip trivia and administration", "never join two questions",
                     "Write every card -- front and back -- in English only"):
            self.assertIn(rule, prompt)
        self.assertTrue(prompt.endswith("DOCUMENT TEXT:\nA heap is a tree.\nEND OF DOCUMENT TEXT"))
        with self.assertRaises(KeyError):
            flashcard_service._prompt("doc.pdf", "text", 1, 1, 12, "klingon")

    def test_a_later_part_is_scoped_and_told_the_earlier_questions(self):
        prompt = flashcard_service._prompt("doc.pdf", "Text.", 2, 3, 6, "auto", ["What is a heap?"])
        self.assertIn("It is part 2 of 3 of one document", prompt)
        self.assertIn("do not ask them again, in any wording): What is a heap?.", prompt)
        many = [f"Question number {index} about a long subject name?" for index in range(200)]
        note = flashcard_service._earlier_questions_note(many)
        self.assertLessEqual(len(note), flashcard_service.MAX_EARLIER_QUESTIONS_CHARS + 200)
        self.assertIn(many[-1], note)   # the latest questions are kept when not all fit


if __name__ == "__main__":
    unittest.main()
