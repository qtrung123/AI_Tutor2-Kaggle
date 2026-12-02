"""Regression tests for Summary evidence (_summary_topic_evidence).

Summary needs each topic's text exactly once and complete. The shared membership seeds used by Quiz and
Flashcards (get_schema_topic_evidence) repeat CHUNK_OVERLAP text, drop topic-level text in chunks that
also touch a subtopic, and label fragments with the chunk's primary subtopic.
"""
import textwrap
import unittest
from unittest.mock import patch

from langchain_core.documents import Document

from backend import summary_service
from backend.ingest import add_topic_metadata, split_documents
from backend.topic_extractor import TopicExtractor

SENTENCE = ("The scheduler assigns processor time to ready processes according to a policy that balances "
            "throughput, response time and fairness across every workload. ")


def _body(label: str, size: int) -> str:
    text = " ".join(f"{label} note {index}: {SENTENCE}" for index in range(size // len(SENTENCE) + 1))[:size]
    return "\n".join(textwrap.wrap(text, 90))   # pypdf-like: a newline every ~90 characters, no blank lines


def _pages() -> list[str]:
    return [
        "Section 1: Process Scheduling\n" + _body("intro", 420) + "\nScheduling Criteria\n" + _body("criteria", 900)
        + "\nSection 2: Short Topic\n" + _body("short", 260),
        "Section 3: Memory Management\n" + _body("memory", 1500) + "\nPaging Hardware\n" + _body("paging", 700),
    ]


class SummaryEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.documents = [Document(page_content=page, metadata={
            "page": index, "source": "notes.pdf", "document_id": "notes.pdf", "owner_id": "owner",
        }) for index, page in enumerate(_pages())]
        chunks = split_documents(self.documents)
        self.topics = add_topic_metadata(self.documents, chunks, [f"hash_{index}" for index in range(len(chunks))],
                                         TopicExtractor())
        self.records = [{"content": chunk.page_content, "metadata": {**chunk.metadata, "chunk": index}}
                        for index, chunk in enumerate(chunks)]
        self.page_text = {index: page for index, page in enumerate(_pages())}

    def evidence(self, topic: dict) -> list[dict]:
        with patch.object(summary_service, "get_document_chunks", return_value=self.records):
            return summary_service._summary_topic_evidence("notes.pdf", topic, "owner")

    def topic(self, name_prefix: str) -> dict:
        return next(topic for topic in self.topics if topic["name"].startswith(name_prefix))

    def expected_text(self, topic: dict) -> str:
        """The topic's exact source text: its half-open boundary, page by page."""
        start, end = topic["boundary"]["start"], topic["boundary"]["end"]
        parts = []
        for page in range(start["page_index"], end["page_index"] + 1):
            text = self.page_text[page]
            lower = start["char_offset"] if page == start["page_index"] else 0
            upper = end["char_offset"] if page == end["page_index"] else len(text)
            parts.append(text[lower:upper])
        return "".join(parts)

    def test_fixture_has_overlapping_chunks_shared_chunks_and_subtopics(self):
        self.assertEqual([topic["name"] for topic in self.topics],
                         ["Section 1: Process Scheduling", "Section 2: Short Topic", "Section 3: Memory Management"])
        self.assertEqual([sub["name"] for sub in self.topic("Section 1")["subtopics"]], ["Scheduling Criteria"])
        page0 = [record for record in self.records if record["metadata"]["page"] == 0]
        ranges = [(r["metadata"]["start_index"], r["metadata"]["start_index"] + len(r["content"])) for r in page0]
        self.assertTrue(any(next_start < end for (_, end), (next_start, _) in zip(ranges, ranges[1:])))   # CHUNK_OVERLAP

    def test_chunk_overlap_text_appears_once_and_topic_text_is_complete(self):
        for topic in self.topics:
            with self.subTest(topic=topic["name"]):
                evidence = self.evidence(topic)
                # Joined evidence equals the source text exactly: no overlap repeated, nothing missing.
                self.assertEqual("".join(item["content"] for item in evidence), self.expected_text(topic))
                self.assertGreater(len(evidence), 1)   # the topic spans several overlapping chunks

    def test_topics_sharing_a_chunk_get_only_their_own_text(self):
        short, section_one = self.topic("Section 2"), self.topic("Section 1")
        shared = {item["metadata"]["chunk_id"] for item in self.evidence(short)} & \
                 {item["metadata"]["chunk_id"] for item in self.evidence(section_one)}
        self.assertTrue(shared)   # the boundary between the two topics falls inside one chunk
        short_text = "".join(item["content"] for item in self.evidence(short))
        self.assertTrue(short_text.startswith("Section 2: Short Topic"))
        self.assertNotIn("criteria note", short_text)
        self.assertNotIn("Section 2", "".join(item["content"] for item in self.evidence(section_one)))
        # Together the topics cover the document exactly once.
        self.assertEqual("".join("".join(item["content"] for item in self.evidence(topic)) for topic in self.topics),
                         "".join(self.page_text[page] for page in sorted(self.page_text)))

    def test_topic_level_text_outside_subtopic_boundaries_is_kept_and_labeled(self):
        topic = self.topic("Section 1")
        subtopic_id = topic["subtopics"][0]["subtopic_id"]
        evidence = self.evidence(topic)
        topic_level = "".join(item["content"] for item in evidence if item["metadata"]["subtopic_id"] == "")
        in_subtopic = "".join(item["content"] for item in evidence if item["metadata"]["subtopic_id"] == subtopic_id)
        self.assertIn("intro note 0", topic_level)
        self.assertNotIn("Scheduling Criteria", topic_level)
        self.assertTrue(in_subtopic.startswith("Scheduling Criteria"))
        self.assertNotIn("intro note", in_subtopic)
        self.assertEqual(topic_level + in_subtopic, self.expected_text(topic))   # nothing outside both is lost

    def test_prompt_labels_follow_the_subtopic_each_piece_belongs_to(self):
        topic = self.topic("Section 1")
        subtopic_id = topic["subtopics"][0]["subtopic_id"]
        evidence = self.evidence(topic)
        prompt = summary_service._topic_prompt("notes.pdf", [(topic, evidence)], False)
        for item in evidence:
            expected = subtopic_id if "criteria note" in item["content"] or "Scheduling Criteria" in item["content"] \
                else "TOPIC_LEVEL"
            self.assertIn(f"subtopic_id={expected}]\n{item['content'].strip()[:60]}", prompt)

    def test_legacy_topic_without_boundary_keeps_primary_chunk_lookup(self):
        legacy = {"topic_id": "topic_001", "name": "Legacy", "subtopics": []}
        chunk = {"content": "legacy evidence", "metadata": {"chunk_id": "c1"}}
        with patch.object(summary_service, "get_topic_chunks", return_value=[chunk]) as lookup, \
             patch.object(summary_service, "get_document_chunks") as document_chunks:
            self.assertEqual(summary_service._summary_topic_evidence("notes.pdf", legacy, "owner"), [chunk])
        lookup.assert_called_once_with("notes.pdf", "topic_001", "owner")
        document_chunks.assert_not_called()


if __name__ == "__main__":
    unittest.main()
