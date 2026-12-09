"""Topic labels of document-based flashcards, on a document whose schema topics own no primary chunk.

Ingest keeps a topic when its boundary overlaps indexed text (resolve_topic_evidence), but map_chunks
stamps each chunk with a single winner-takes-all topic_id, so a short section between two long ones is in
the registry while no chunk carries its topic_id. Cards are generated for the whole document (topics are
never used to generate them) and then labeled with the topic whose boundary-clipped evidence they match
best, so a short topic still gets its own cards in the Study Cards topic filter and topic-scoped quizzes.
"""
import tempfile
import textwrap
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from langchain_core.documents import Document

from backend import auth_store, flashcard_service, flashcard_store, indexed_document_store
from backend.assessment_planner import resolve_topic_evidence
from backend.ingest import split_documents
from backend.topic_extractor import TopicExtractor

DOCUMENT_ID = "dense.pdf"
# One distinctive term per section, as real sections differ in vocabulary; the rest is shared text.
WORDS = ("alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf")


def body(word: str) -> str:
    return (f"The {word} subsystem manages {word} resources so that user programs can share hardware safely. "
            f"It exposes {word} calls and enforces protection boundaries between address spaces. ")
# Long sections around very short ones, laid out like pypdf text (a newline every ~90 chars).
SECTION_SIZES = (1200, 150, 1200, 120, 400, 140, 1200)


def _indexed_dense_document(owner_id: str) -> tuple[list[dict], list[dict]]:
    """Run the ingest topic steps (add_topic_metadata, minus the LLM refiner) in memory."""
    sections = [f"Section {index + 1}: Topic Number {index + 1}\n" + "\n".join(textwrap.wrap((body(WORDS[index]) * 20)[:size], 90))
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


class SectionCardsLlm:
    """Answers for the whole document with one card per section, about that section's distinctive term."""
    calls: list[str] = []

    def __init__(self, **_kwargs):
        pass

    def invoke(self, prompt):
        self.calls.append(prompt)
        words = [word for word in WORDS if f"The {word} subsystem" in prompt]
        content = "\n\n".join(f"Q: What does the {word} subsystem manage?\nA: The {word} subsystem manages {word} resources."
                                for word in words)
        return type("Response", (), {"content": content, "response_metadata": {"done_reason": "stop"}})()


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
            "topics": self.topics, "title": "Dense Notes",
        })

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()
        self.temp.cleanup()

    def primary_chunks(self, _document_id, topic_id, _owner_id):
        """What the vector store returns for a topic_id filter: chunks whose primary topic it is."""
        return [record for record in self.records if record["metadata"].get("topic_id") == topic_id]

    def generate(self):
        SectionCardsLlm.calls = []
        with patch.object(flashcard_service, "get_document_chunks", return_value=self.records), \
             patch.object(flashcard_service, "ChatOllama", SectionCardsLlm), \
             patch.object(flashcard_service, "resolve_generation_model", return_value="runtime-model"):
            return flashcard_service.generate_flashcards(self.owner, DOCUMENT_ID, model_id="model-a")

    def short_topics(self) -> list[dict]:
        owned = Counter(record["metadata"].get("topic_id") for record in self.records)
        return [topic for topic in self.topics if not owned.get(topic["topic_id"])]

    def card_for(self, result, topic):
        word = WORDS[self.topics.index(topic)]
        return next(card for card in result["cards"] if f"the {word} subsystem" in card["front"])

    def test_fixture_reproduces_registry_topics_without_primary_chunks(self):
        # Every registry topic has boundary evidence, yet some own no chunk of their own.
        self.assertEqual(len(self.topics), len(SECTION_SIZES))
        self.assertTrue(all(resolve_topic_evidence(topic, self.records) for topic in self.topics))
        self.assertGreaterEqual(len(self.short_topics()), 1)

    def test_one_call_covers_every_section_in_document_order(self):
        result = self.generate()
        self.assertEqual(len(SectionCardsLlm.calls), 1)
        self.assertEqual(len(result["cards"]), len(SECTION_SIZES))
        self.assertEqual([card["topic_id"] for card in result["cards"]], [topic["topic_id"] for topic in self.topics])
        self.assertEqual(result["topic_ids"], flashcard_service.DOCUMENT_SCOPE)

    def test_short_topic_without_own_chunk_labels_its_cards(self):
        result = self.generate()
        for short in self.short_topics():
            with self.subTest(topic=short["name"]):
                card = self.card_for(result, short)
                self.assertEqual((card["topic_id"], card["topic_name"]), (short["topic_id"], short["name"]))
                evidence_ids = {record["metadata"]["chunk_id"] for record in resolve_topic_evidence(short, self.records)}
                self.assertTrue(card["source_chunk_ids"])
                self.assertTrue(set(card["source_chunk_ids"]) <= evidence_ids)

    def test_primary_topic_id_lookup_alone_would_mislabel_this_document(self):
        # Documents why labels come from boundary evidence: the short topics own no chunk of their own.
        self.assertTrue(all(not self.primary_chunks(DOCUMENT_ID, topic["topic_id"], self.owner)
                            for topic in self.short_topics()))


class LabelFallbackTests(unittest.TestCase):
    CHUNKS = [{"content": "A trie stores strings by their prefixes.", "metadata": {"chunk_id": "k1", "topic_id": "t1"}},
              {"content": "A hash table maps keys to buckets.", "metadata": {"chunk_id": "k2", "topic_id": "t2"}}]
    TOPICS = [{"topic_id": "t1", "name": "Tries", "subtopics": []}, {"topic_id": "t2", "name": "Hashing", "subtopics": []}]

    def test_legacy_topics_without_boundary_use_their_primary_chunks(self):
        index = flashcard_service.label_index(self.CHUNKS, self.TOPICS, "Doc")
        card = {"front": "How does a hash table place keys?", "back": "It maps keys to buckets."}
        self.assertEqual(flashcard_service.attribute_card(card, index, "Doc")["topic_name"], "Hashing")

    def test_a_card_matching_no_piece_belongs_to_the_whole_document(self):
        index = flashcard_service.label_index(self.CHUNKS, self.TOPICS, "Doc")
        card = {"front": "What is recursion?", "back": "Recursion calls itself."}
        self.assertEqual(flashcard_service.attribute_card(card, index, "Doc"),
                         {"topic_id": "document", "topic_name": "Doc", "subtopic_id": None, "subtopic_name": None,
                          "source_chunk_ids": []})

    def test_a_document_without_topics_is_labeled_by_its_chunks(self):
        index = flashcard_service.label_index(self.CHUNKS, [], "Doc")
        card = {"front": "How does a trie store strings?", "back": "A trie stores strings by their prefixes."}
        fields = flashcard_service.attribute_card(card, index, "Doc")
        self.assertEqual((fields["topic_id"], fields["topic_name"], fields["source_chunk_ids"]), ("document", "Doc", ["k1"]))


if __name__ == "__main__":
    unittest.main()
