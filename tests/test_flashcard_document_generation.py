"""Document-based Flashcards (FLASHCARD_VERSION v4): one set for the whole PDF from the Summary's text
pipeline, coverage of later sections, a plain-text Q/A reply, and compatibility with saved v3 sets.
Card validation and duplicates: test_flashcard_quality.py; retries: test_flashcard_reliability.py;
topic labels: test_flashcard_boundary_evidence.py."""

import unittest
from unittest.mock import patch

from backend import flashcard_service, flashcard_store
from flashcard_fixtures import (
    DOCUMENT_ID, GOOD_REPLY_CARDS, MODEL_ID, PAGES, RUNTIME_MODEL, FlashcardStoreTestCase, ScriptedLlm,
    chunks, page_chunks,
)


class DocumentGenerationTests(FlashcardStoreTestCase):
    def test_one_call_reads_the_whole_cleaned_document_and_saves_one_labeled_set(self):
        result = self.generate()
        self.assertEqual((result["llm_calls"], len(ScriptedLlm.prompts)), (1, 1))
        prompt = ScriptedLlm.prompts[0]
        self.assertIn("It is the complete document.", prompt)
        for _topic, _subtopic, _chunk, text in PAGES:   # the later section is in the same single prompt
            self.assertIn(text, prompt)
        self.assertNotIn("TOPIC_ID", prompt)
        self.assertEqual(len(result["cards"]), GOOD_REPLY_CARDS)
        self.assertEqual(result["flashcard_version"], flashcard_service.FLASHCARD_VERSION)
        self.assertEqual(result["topic_ids"], flashcard_service.DOCUMENT_SCOPE)
        self.assertEqual([card["topic_id"] for card in result["cards"]], ["arrays"] * 3 + ["heaps"] * 2)
        self.assertEqual(ScriptedLlm.options[0]["num_ctx"], 16384)   # the Chat/Quiz window for a short document
        self.assertEqual(ScriptedLlm.options[0]["temperature"], 0)
        self.assertNotIn("format", ScriptedLlm.options[0])   # plain text, not constrained JSON

    def test_page_headers_and_footers_are_removed_like_in_the_summary(self):
        footer = "CS201 Data Structures - Lecture 2"
        pages = [(topic, subtopic, chunk, f"{footer}\n{text}") for topic, subtopic, chunk, text in PAGES * 2]
        pages = [(topic, subtopic, f"{chunk}_{index}", text) for index, (topic, subtopic, chunk, text) in enumerate(pages)]
        result = self.generate(chunk_source=page_chunks(pages))
        self.assertEqual(ScriptedLlm.prompts[0].count(footer), 1)   # kept once, as the Summary does
        self.assertGreaterEqual(result["metrics"]["page_noise_lines_removed"], 3)

    def test_long_document_gets_one_call_per_part_with_balanced_targets(self):
        names = ("stack", "queue", "deque", "tree")
        pages = [("heaps", "", f"p{index}", f"Section {name}. The {name} structure keeps its {name} invariant after "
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
        pages = [("heaps", "", f"p{index}", f"Section {name}. The {name} structure keeps its {name} invariant. " * 40)
                 for index, name in enumerate(names)]   # two pages of ~2500 characters: two parts of 3000
        replies = ["Q: Which invariant does the stack structure keep?\nA: The stack structure keeps its stack invariant.",
                   "nothing usable", "still nothing"]
        with patch.object(flashcard_service, "SUMMARY_PART_CHARS", 3000):
            result = self.generate(replies, chunk_source=page_chunks(pages))
        self.assertEqual(len(result["cards"]), 1)
        self.assertEqual(result["metrics"]["parts_without_cards"], [2])

    def test_topic_ids_are_validated_but_never_restrict_generation(self):
        with self.assertRaisesRegex(ValueError, "not part of this document"):
            self.generate(topic_ids=["missing"])
        result = self.generate(topic_ids=["heaps"])
        self.assertEqual({card["topic_id"] for card in result["cards"]}, {"arrays", "heaps"})

    def test_document_without_text_is_a_clear_error(self):
        with self.assertRaisesRegex(ValueError, "no indexed text"):
            self.generate(chunk_source=lambda _document_id, _owner_id: [])
        self.assertEqual(ScriptedLlm.prompts, [])


class WithoutExtractedTopicsTests(FlashcardStoreTestCase):
    """Generation needs only the indexed text: no topics, or the Topic Extractor's fallback topic."""
    topics = []

    def test_a_document_without_topics_gets_cards_labeled_as_the_whole_document(self):
        untagged = lambda d, o: [{**chunk, "metadata": {key: value for key, value in chunk["metadata"].items()   # noqa: E731
                                                      if key not in ("topic_id", "subtopic_id")}}
                                 for chunk in chunks(d, o)]
        result = self.generate(chunk_source=untagged)
        self.assertEqual(len(result["cards"]), GOOD_REPLY_CARDS)
        self.assertEqual({(card["topic_id"], card["topic_name"]) for card in result["cards"]},
                         {("document", DOCUMENT_ID)})   # the title the UI shows: the file name
        self.assertTrue(all(card["source_chunk_ids"] for card in result["cards"]))
        self.assertEqual(self.cached()["set_id"], result["set_id"])   # cached like any other set
        self.assertEqual(self.cached(cache_only=True)["set_id"], result["set_id"])


class FallbackTopicTests(FlashcardStoreTestCase):
    topics = [{"topic_id": "topic_document_overview", "name": "Document Overview", "subtopics": []}]

    def test_the_topic_extractors_fallback_topic_labels_every_card(self):
        overview = lambda d, o: [{**chunk, "metadata": {**chunk["metadata"], "topic_id": "topic_document_overview",   # noqa: E731
                                                      "subtopic_id": ""}} for chunk in chunks(d, o)]
        result = self.generate(chunk_source=overview)
        self.assertEqual({card["topic_id"] for card in result["cards"]}, {"topic_document_overview"})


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


class SavedSetCompatibilityTests(FlashcardStoreTestCase):
    def save_v3_set(self, topic_ids=("arrays", "heaps")):
        identity = {"owner_id": self.owner, "document_id": DOCUMENT_ID, "document_hash": "hash-1",
                    "topic_schema_version": 2, "flashcard_version": "grounded_flashcards_v3", "model_id": MODEL_ID,
                    "runtime_model": RUNTIME_MODEL, "topic_ids": list(topic_ids), "flashcard_language": "auto"}
        return flashcard_store.save_flashcards(identity, [{
            "topic_id": "heaps", "topic_name": "Binary Heaps", "front": "Old question?", "back": "Old answer.",
            "source_chunk_ids": ["c2"], "is_favorite": True,
        }])

    def test_saved_topic_based_set_is_still_served_and_counted(self):
        saved = self.save_v3_set()
        for result in (self.cached(cache_only=True), self.cached()):
            self.assertTrue(result["cache_hit"])
            self.assertEqual(result["set_id"], saved["set_id"])
            self.assertEqual(result["flashcard_version"], "grounded_flashcards_v3")
            self.assertTrue(result["cards"][0]["is_favorite"])   # learner state survives the upgrade
        info = flashcard_store.get_latest_flashcard_set_info(
            self.owner, DOCUMENT_ID, "hash-1", 2, flashcard_service.ACCEPTED_FLASHCARD_VERSIONS)
        self.assertEqual((info["set_id"], info["card_count"]), (saved["set_id"], 1))

    def test_a_v3_set_for_one_topic_is_found_only_when_that_topic_is_requested(self):
        saved = self.save_v3_set(["heaps"])
        self.assertEqual(self.cached(cache_only=True)["status"], "not_generated")
        self.assertEqual(self.cached(cache_only=True, topic_ids=["heaps"])["set_id"], saved["set_id"])

    def test_regenerate_replaces_it_with_a_document_based_set(self):
        self.save_v3_set()
        regenerated = self.generate(regenerate=True)
        self.assertEqual(regenerated["flashcard_version"], flashcard_service.FLASHCARD_VERSION)
        self.assertEqual(self.cached()["set_id"], regenerated["set_id"])
        self.assertEqual(flashcard_store.list_flashcards(self.owner, DOCUMENT_ID)[0]["set_id"], regenerated["set_id"])
        info = flashcard_store.get_latest_flashcard_set_info(
            self.owner, DOCUMENT_ID, "hash-1", 2, flashcard_service.ACCEPTED_FLASHCARD_VERSIONS)
        self.assertEqual(info["set_id"], regenerated["set_id"])

    def test_older_formats_are_not_served(self):
        identity = {"owner_id": self.owner, "document_id": DOCUMENT_ID, "document_hash": "hash-1",
                    "topic_schema_version": 2, "flashcard_version": "grounded_flashcards_v2", "model_id": MODEL_ID,
                    "runtime_model": RUNTIME_MODEL, "topic_ids": ["arrays", "heaps"], "flashcard_language": "auto"}
        flashcard_store.save_flashcards(identity, [{"topic_id": "heaps", "topic_name": "Binary Heaps",
                                                    "front": "Malformed v2?", "back": "Card."}])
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
