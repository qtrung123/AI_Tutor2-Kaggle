"""Regression tests for flashcard quality (FLASHCARD_VERSION v3).

Administrative-only topics get no cards, every topic with subject matter (however short) must get cards,
cards are one fact each, numbers must come from the evidence, the same question is never asked twice,
and the evidence is the topic's contiguous text.
"""
import json
import tempfile
import textwrap
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from langchain_core.documents import Document

from backend import auth_store, flashcard_service, flashcard_store, indexed_document_store, summary_service
from backend.ingest import add_topic_metadata, split_documents
from backend.topic_extractor import TopicExtractor

BOUNDARY = {"start": {}, "end": {}}
TOPICS = [
    {"topic_id": "title", "name": "Example College Course 1.234", "boundary": BOUNDARY, "subtopics": []},
    {"topic_id": "short", "name": "Algorithm", "boundary": BOUNDARY, "subtopics": []},
    {"topic_id": "sched", "name": "Round Robin", "boundary": BOUNDARY, "subtopics": []},
]
LONG = ("Round robin scheduling gives each ready process a time quantum of 10 milliseconds in turn. "
        "A preempted process returns to the tail of the ready queue. ") * 6
EVIDENCE = {   # chunk aliases in the prompt: t1 -> C1, k1 -> C2, s1 -> C3
    "title": [{"content": "Example College Course 1.234\nInstructors: A. Author, B. Writer\nSpring 2020\n"
                          "For information about citing these materials or our Terms of Use, visit: https://example.edu/terms",
               "metadata": {"chunk_id": "t1", "page": 0}}],
    "short": [{"content": "Algorithm\nAn algorithm maps each input to a single output.\n"
                          "It solves a problem if it returns a correct output for every input.",
               "metadata": {"chunk_id": "k1", "page": 0}}],
    "sched": [{"content": LONG, "metadata": {"chunk_id": "s1", "page": 1}}],
}
SHORT_CARD = {"front": "What does an algorithm map each input to?", "back": "A single output.", "source_chunk_ids": ["C2"]}
GOOD = {"front": "What does round robin give each ready process?",
        "back": "Each ready process gets a time quantum of 10 milliseconds in turn.", "source_chunk_ids": ["C3"]}


def _reply(groups: dict) -> str:
    return json.dumps({"topics": [{"topic_id": topic_id, "cards": cards} for topic_id, cards in groups.items()]})


class FakeLlm:
    replies: list = []
    prompts: list = []

    def __init__(self, **_kwargs):
        pass

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return type("Response", (), {"content": self.replies.pop(0), "response_metadata": {}})()


class AdministrativeDetectionTests(unittest.TestCase):
    def detect(self, text: str, name: str = "Heading") -> bool:
        return flashcard_service._is_administrative_only({"name": name, "subtopics": []}, [{"content": text}])

    def test_title_blocks_licence_pages_and_people_or_date_lines_are_administrative(self):
        for text in (
            "Spring 2020\nFor information about citing these materials or our Terms of Use, visit: https://ocw.example.edu/terms",
            "Example State University\nDepartment of Computer Science\nInstructors: A. Author, B. Writer\nFall 2023",
            "© 2021 Example Press. All rights reserved.\nLicensed under Creative Commons BY-NC-SA.",
            "Prepared by: C. Teacher\nMarch 3, 2022\nContact: c.teacher@example.edu",
        ):
            with self.subTest(text=text):
                self.assertTrue(self.detect(text))

    def test_any_subject_matter_keeps_the_topic_even_when_short(self):
        for text in (
            "An algorithm maps each input to a single output.",
            "Static Array (L01) Insertion Sort (L03)\nLinked List (L02) Selection Sort (L03)",
            "1 def birthday_match(students):\n2 n = len(students)",
            "Example College\nThe goal of this class is to teach you to solve computation problems.",
            "HTTP servers listen on port 80 for requests.",
            "TCP is reliable.",           # very short, but no administrative marker at all
            "Mutex",
        ):
            with self.subTest(text=text):
                self.assertFalse(self.detect(text))

    def test_heading_lines_alone_are_not_subject_matter(self):
        topic = {"name": "Closing Notes", "subtopics": [{"name": "Further Reading"}]}
        self.assertTrue(flashcard_service._is_administrative_only(
            topic, [{"content": "Closing Notes\nFurther Reading\nhttps://example.edu/reading"}]))


class FlashcardQualityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        db = Path(self.temp.name) / "cards.db"
        self.patches = [
            patch.object(auth_store, "DATABASE_PATH", db),
            patch.object(indexed_document_store, "DATABASE_PATH", db),
            patch.object(flashcard_store, "DATABASE_PATH", db),
            patch.object(indexed_document_store, "INDEXED_FILES_PATH", Path(self.temp.name) / "missing.json"),
        ]
        for item in self.patches:
            item.start()
        self.owner = auth_store.create_user("Alice", "alice-quality@example.com", "long-password-a")["id"]
        indexed_document_store.upsert_indexed_document(self.owner, "notes.pdf", {
            "hash": "hash-1", "chunks": 3, "path": "notes.pdf", "topic_schema_version": 8, "topics": TOPICS,
        })

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()
        self.temp.cleanup()

    def generate(self, *replies: str, topic_ids=None):
        FakeLlm.replies, FakeLlm.prompts = list(replies), []
        with patch.object(flashcard_service, "_topic_evidence", side_effect=lambda _d, t, _o: EVIDENCE[t["topic_id"]]), \
             patch.object(flashcard_service, "ChatOllama", FakeLlm), \
             patch.object(flashcard_service, "resolve_generation_model", return_value="runtime-model"):
            return flashcard_service.generate_flashcards(self.owner, "notes.pdf", topic_ids, "model-a")

    def test_all_topics_skips_the_administrative_topic_and_keeps_the_short_knowledge_topic(self):
        result = self.generate(_reply({"short": [SHORT_CARD], "sched": [GOOD]}))
        self.assertEqual([card["topic_id"] for card in result["cards"]], ["short", "sched"])
        self.assertEqual(result["topic_ids"], ["title", "short", "sched"])
        self.assertEqual(result["llm_calls"], 1)
        self.assertNotIn("TOPIC_ID: title", FakeLlm.prompts[0])
        self.assertIn("TOPIC_ID: short", FakeLlm.prompts[0])

    def test_a_short_knowledge_topic_with_an_empty_card_list_is_retried(self):
        result = self.generate(_reply({"short": [], "sched": [GOOD]}), _reply({"short": [SHORT_CARD]}))
        self.assertEqual(result["llm_calls"], 2)
        self.assertEqual([card["topic_id"] for card in result["cards"]], ["short", "sched"])
        self.assertIn("TOPIC_ID: short", FakeLlm.prompts[1])
        self.assertNotIn("TOPIC_ID: sched", FakeLlm.prompts[1])

    def test_a_short_knowledge_topic_that_never_gets_a_card_fails_instead_of_being_skipped(self):
        with self.assertRaises(flashcard_service.FlashcardGenerationError) as raised:
            self.generate(_reply({"short": [], "sched": [GOOD]}), _reply({"short": []}))
        self.assertIn("short", str(raised.exception))

    def test_a_short_knowledge_topic_selected_alone_gets_cards(self):
        # Aliases are renumbered for a smaller selection, so this card cites the real chunk ID instead.
        result = self.generate(_reply({"short": [{**SHORT_CARD, "source_chunk_ids": ["k1"]}]}), topic_ids=["short"])
        self.assertEqual([card["front"] for card in result["cards"]], [SHORT_CARD["front"]])

    def test_an_administrative_topic_selected_alone_reports_no_study_content(self):
        with self.assertRaisesRegex(ValueError, "no study content"):
            self.generate(topic_ids=["title"])
        self.assertEqual(FakeLlm.prompts, [])

    def test_numbers_must_come_from_the_evidence(self):
        unsupported = {**GOOD, "front": "How long is the round robin time quantum?", "back": "The quantum is 20 milliseconds."}
        result = self.generate(_reply({"short": [SHORT_CARD], "sched": [unsupported, GOOD]}))
        self.assertEqual([card["back"] for card in result["cards"] if card["topic_id"] == "sched"], [GOOD["back"]])

    def test_one_fact_cards_reject_double_questions_and_overlong_answers(self):
        double = {**GOOD, "front": "What is round robin? Where does a preempted process go?"}
        overlong = {**GOOD, "front": "Explain round robin scheduling.", "back": " ".join(["detail"] * 61)}
        result = self.generate(_reply({"short": [SHORT_CARD], "sched": [double, overlong, GOOD]}))
        self.assertEqual([card["front"] for card in result["cards"] if card["topic_id"] == "sched"], [GOOD["front"]])

    def test_the_same_question_is_kept_once_even_with_another_answer(self):
        again = {**GOOD, "front": "what does Round Robin give each ready process", "back": "A turn on the processor."}
        tail = {"front": "Where does a preempted process return?", "back": "To the tail of the ready queue.",
                "source_chunk_ids": ["C3"]}
        result = self.generate(_reply({"short": [SHORT_CARD], "sched": [GOOD, again, tail]}))
        self.assertEqual([card["front"] for card in result["cards"] if card["topic_id"] == "sched"],
                         [GOOD["front"], tail["front"]])

    def test_prompt_states_the_quality_and_grounding_rules(self):
        self.generate(_reply({"short": [SHORT_CARD], "sched": [GOOD]}))
        prompt = FakeLlm.prompts[0]
        for rule in ("Never make a card about administrative material", "give each block at least one card",
                     "One card, one fact.", "Never pair items from different\ncolumns",
                     "ask only about what the code visibly does", "never compute, round, or invent a number",
                     "never ask the same question twice"):
            with self.subTest(rule=rule):
                self.assertIn(rule, prompt)

    def test_version_change_keeps_older_sets_out_of_the_cache(self):
        self.assertEqual(flashcard_service.FLASHCARD_VERSION, "grounded_flashcards_v3")


class FlashcardEvidenceTests(unittest.TestCase):
    def test_boundary_topic_reads_contiguous_evidence_once_with_correct_subtopic_labels(self):
        body = "\n".join(textwrap.wrap(" ".join(
            f"Step {index}: the scheduler assigns processor time to ready processes by policy." for index in range(40)), 90))
        page = (f"Section 1: Scheduling\n{body[:500]}\nScheduling Criteria\n{body[500:1500]}\n"
                f"Section 2: Memory\n{body[1500:2600]}")
        documents = [Document(page_content=page, metadata={"page": 0, "source": "n.pdf", "document_id": "n.pdf",
                                                            "owner_id": "o"})]
        chunks = split_documents(documents)
        topics = add_topic_metadata(documents, chunks, [f"h_{i}" for i in range(len(chunks))], TopicExtractor())
        records = [{"content": c.page_content, "metadata": {**c.metadata, "chunk": i}} for i, c in enumerate(chunks)]
        topic = topics[0]
        with patch.object(summary_service, "get_document_chunks", return_value=records):
            evidence = flashcard_service._topic_evidence("n.pdf", topic, "o")
        expected = page[:topic["boundary"]["end"]["char_offset"]]
        self.assertEqual("".join(item["content"] for item in evidence), expected)   # no CHUNK_OVERLAP repeat
        prompt = flashcard_service._prompt("n.pdf", [(topic, evidence)], "english",
                                           flashcard_service._chunk_refs([(topic, evidence)]))
        lines = [line for line in prompt.split("EVIDENCE:", 1)[1].splitlines() if line.strip() and "[chunk_id=" not in line]
        self.assertEqual([line for line, count in Counter(lines).items() if count > 1 and line != "END_TOPIC"], [])
        subtopic_id = topic["subtopics"][0]["subtopic_id"]
        self.assertIn(f"subtopic_id={subtopic_id}]\nScheduling Criteria", prompt)
        self.assertTrue({item["metadata"]["chunk_id"] for item in evidence} <= {f"h_{i}" for i in range(len(chunks))})

    def test_legacy_topic_without_boundary_reads_primary_chunks(self):
        chunk = {"content": "legacy", "metadata": {"chunk_id": "c1"}}
        with patch.object(flashcard_service, "get_topic_chunks", return_value=[chunk]) as lookup:
            self.assertEqual(flashcard_service._topic_evidence("n.pdf", {"topic_id": "t1", "name": "T"}, "o"), [chunk])
        lookup.assert_called_once_with("n.pdf", "t1", "o")


if __name__ == "__main__":
    unittest.main()
