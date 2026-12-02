"""Regression: flashcards for schema topics that own no primary chunk.

Ingest keeps a topic when its boundary overlaps indexed text (resolve_topic_evidence), but
map_chunks stamps each chunk with a single winner-takes-all topic_id. A short section between two
long ones therefore appears in the registry while no chunk carries its topic_id. Flashcards used
to look chunks up by that topic_id and failed with "One or more selected topics have no indexed
evidence."; they now read boundary-clipped evidence like Summary and Quiz.
"""
import re
import tempfile
import textwrap
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from langchain_core.documents import Document

from backend import (
    auth_store, document_retrieval, flashcard_service, flashcard_store, indexed_document_store, summary_service,
)
from backend.assessment_planner import resolve_topic_evidence
from backend.ingest import split_documents
from backend.topic_extractor import TopicExtractor

DOCUMENT_ID = "dense.pdf"
BODY = ("The kernel manages processes, memory and devices so that user programs can share hardware safely. "
        "It exposes system calls and enforces protection boundaries between address spaces. ")
# Long sections around very short ones, laid out like pypdf text (a newline every ~90 chars).
SECTION_SIZES = (1200, 150, 1200, 120, 400, 140, 1200)


def _indexed_dense_document(owner_id: str) -> tuple[list[dict], list[dict]]:
    """Run the ingest topic steps (add_topic_metadata, minus the LLM refiner) in memory."""
    sections = [f"Section {index + 1}: Topic Number {index + 1}\n" + "\n".join(textwrap.wrap((BODY * 20)[:size], 90))
                for index, size in enumerate(SECTION_SIZES)]
    text = "\n".join(sections)
    documents = [Document(page_content=text[start:start + 2400], metadata={
        "page": page, "source": DOCUMENT_ID, "document_id": DOCUMENT_ID, "owner_id": owner_id,
    }) for page, start in enumerate(range(0, len(text), 2400))]
    chunks = split_documents(documents)
    extractor = TopicExtractor(llm_refiner=None)
    topics, headings = extractor.extract(documents)
    extractor.map_chunks(chunks, documents, topics, headings)
    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = f"hash_{index}"
    records = [{"content": chunk.page_content, "metadata": dict(chunk.metadata)} for chunk in chunks]
    usable = [topic for topic in topics if resolve_topic_evidence(topic, records)]
    if usable and len(usable) != len(topics):
        extractor.map_chunks(chunks, documents, usable, headings)
    records = [{"content": chunk.page_content, "metadata": {**chunk.metadata, "chunk": index}}
               for index, chunk in enumerate(chunks)]
    return usable, records


class GroundedFakeLlm:
    """Answers with one card per TOPIC block, citing that block's first chunk alias."""
    calls: list[str] = []

    def __init__(self, **_kwargs):
        pass

    def invoke(self, prompt):
        self.calls.append(prompt)
        groups = []
        for topic_id, name, ref in re.findall(r"TOPIC_ID: (\S+)\nTOPIC_NAME: (.+)\nEVIDENCE:\n\[chunk_id=(\S+) ", prompt):
            number = name.rsplit(" ", 1)[-1]
            groups.append({"topic_id": topic_id, "cards": [{
                "front": f"What does section {number} explain?",
                "back": f"Section {number} explains how the kernel shares hardware safely.",
                "source_chunk_ids": [ref],
            }]})
        return type("Response", (), {"content": __import__("json").dumps({"topics": groups})})()


class FlashcardBoundaryEvidenceTests(unittest.TestCase):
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
        self.owner = auth_store.create_user("Alice", "alice-boundary@example.com", "long-password-a")["id"]
        self.topics, self.records = _indexed_dense_document(self.owner)
        indexed_document_store.upsert_indexed_document(self.owner, DOCUMENT_ID, {
            "hash": "hash", "chunks": len(self.records), "path": DOCUMENT_ID, "topic_schema_version": 7,
            "topics": self.topics,
        })

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()
        self.temp.cleanup()

    def primary_chunks(self, _document_id, topic_id, _owner_id):
        """What the vector store returns for a topic_id filter: chunks whose primary topic it is."""
        return [record for record in self.records if record["metadata"].get("topic_id") == topic_id]

    def generate(self, topic_ids=None):
        GroundedFakeLlm.calls = []
        # Since flashcards v3 the boundary evidence is read through summary_service (contiguous evidence).
        with patch.object(document_retrieval, "get_document_chunks", return_value=self.records), \
             patch.object(summary_service, "get_document_chunks", return_value=self.records), \
             patch.object(document_retrieval, "get_topic_chunks", side_effect=self.primary_chunks), \
             patch.object(flashcard_service, "get_topic_chunks", side_effect=self.primary_chunks), \
             patch.object(flashcard_service, "ChatOllama", GroundedFakeLlm), \
             patch.object(flashcard_service, "resolve_generation_model", return_value="runtime-model"):
            return flashcard_service.generate_flashcards(self.owner, DOCUMENT_ID, topic_ids, "model-a")

    def short_topics(self) -> list[dict]:
        owned = Counter(record["metadata"].get("topic_id") for record in self.records)
        return [topic for topic in self.topics if not owned.get(topic["topic_id"])]

    def test_fixture_reproduces_registry_topics_without_primary_chunks(self):
        # Every registry topic has boundary evidence, yet some own no chunk of their own.
        self.assertEqual(len(self.topics), len(SECTION_SIZES))
        self.assertTrue(all(resolve_topic_evidence(topic, self.records) for topic in self.topics))
        self.assertGreaterEqual(len(self.short_topics()), 1)

    def test_short_topic_without_own_chunk_generates_flashcards(self):
        short = self.short_topics()[0]
        result = self.generate([short["topic_id"]])
        self.assertEqual({card["topic_id"] for card in result["cards"]}, {short["topic_id"]})
        evidence_ids = {record["metadata"]["chunk_id"] for record in resolve_topic_evidence(short, self.records)}
        for card in result["cards"]:
            self.assertTrue(set(card["source_chunk_ids"]) <= evidence_ids)
        # The prompt carries the topic's boundary-clipped text, not the neighbouring topic's chunk.
        self.assertIn(f"TOPIC_ID: {short['topic_id']}", GroundedFakeLlm.calls[0])

    def test_topics_sharing_one_chunk_each_get_cards_grounded_in_that_chunk(self):
        owners_by_chunk: dict[str, list[str]] = {}
        for topic in self.topics:
            for record in resolve_topic_evidence(topic, self.records):
                owners_by_chunk.setdefault(record["metadata"]["chunk_id"], []).append(topic["topic_id"])
        shared_chunk, sharing = next((chunk_id, ids) for chunk_id, ids in owners_by_chunk.items() if len(set(ids)) > 1)
        result = self.generate(list(dict.fromkeys(sharing)))
        self.assertEqual([card["topic_id"] for card in result["cards"]],
                         [topic["topic_id"] for topic in self.topics if topic["topic_id"] in sharing])
        by_id = {topic["topic_id"]: topic for topic in self.topics}
        for card in result["cards"]:
            evidence_ids = {record["metadata"]["chunk_id"]
                            for record in resolve_topic_evidence(by_id[card["topic_id"]], self.records)}
            self.assertIn(shared_chunk, evidence_ids)
            self.assertTrue(card["source_chunk_ids"])
            self.assertTrue(set(card["source_chunk_ids"]) <= evidence_ids)

    def test_all_topics_generation_succeeds_in_document_order(self):
        result = self.generate(None)  # "All Topics": no explicit selection
        self.assertEqual(len(GroundedFakeLlm.calls), 1)
        self.assertEqual([card["topic_id"] for card in result["cards"]], [topic["topic_id"] for topic in self.topics])
        self.assertEqual(result["topic_ids"], [topic["topic_id"] for topic in self.topics])
        prompt = GroundedFakeLlm.calls[0]
        positions = [prompt.index(f"TOPIC_ID: {topic['topic_id']}") for topic in self.topics]
        self.assertEqual(positions, sorted(positions))

    def test_primary_topic_id_lookup_alone_would_reject_this_document(self):
        # Documents the original failure: the old retrieval found nothing for the short topics.
        self.assertTrue(all(not self.primary_chunks(DOCUMENT_ID, topic["topic_id"], self.owner)
                            for topic in self.short_topics()))


if __name__ == "__main__":
    unittest.main()
