"""Shared fixtures for the document-based Flashcards tests: a scripted fake LLM (plain-text Q/A replies), a
small two-topic lecture as indexed chunks, and a temporary owner-scoped store."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend import auth_store, flashcard_service, flashcard_store, indexed_document_store

DOCUMENT_ID = "ds-lecture-2.pdf"
MODEL_ID, RUNTIME_MODEL = "qwen-2.5-7b", "qwen-runtime"
TOPICS = [
    {"topic_id": "arrays", "name": "Dynamic Arrays", "subtopics": [{"subtopic_id": "arrays_growth", "name": "Growth"}]},
    {"topic_id": "heaps", "name": "Binary Heaps", "subtopics": []},
]
# (topic_id, subtopic_id, chunk_id, text): one page each.
PAGES = [
    ("arrays", "arrays_growth", "c1",
     "A dynamic array stores its elements in a contiguous buffer. When the buffer is full, append allocates a "
     "buffer twice as large and copies every element. A single append therefore costs O(n) in the worst case, "
     "but appending is O(1) amortized because doubling makes copies rare."),
    ("heaps", "", "c2",
     "A binary heap is a complete binary tree stored in an array. In a min-heap every parent is smaller than or "
     "equal to its children. Insert places the element at the end and sifts it up, which costs O(log n). "
     "Extract-min swaps the root with the last element and sifts it down, which also costs O(log n)."),
]
GOOD_REPLY = """## Dynamic arrays
Q: What does a dynamic array do when its buffer is full?
A: It allocates a buffer twice as large and copies every element into it.

Q: What is the amortized cost of append in a dynamic array, and why?
A: Append is O(1) amortized because doubling the buffer makes copies rare.

Q: What is the worst-case cost of a single append in a dynamic array?
A: A single append costs O(n) in the worst case, when the buffer must be copied.

## Binary heaps
Q: What property holds between parents and children in a min-heap?
A: Every parent is smaller than or equal to its children.

Q: How does insert work in a binary heap and what does it cost?
A: Insert places the element at the end and sifts it up, which costs O(log n).
"""
GOOD_REPLY_CARDS = 5


def page_chunks(pages):
    def chunks(_document_id, owner_id):
        return [{"content": text, "metadata": {
            "owner_id": owner_id, "document_id": DOCUMENT_ID, "page": page, "start_index": 0, "chunk_id": chunk_id,
            "topic_id": topic_id, "subtopic_id": subtopic_id,
        }} for page, (topic_id, subtopic_id, chunk_id, text) in enumerate(pages, start=1)]
    return chunks


chunks = page_chunks(PAGES)


class Response:
    def __init__(self, content, done_reason="stop"):
        self.content = content
        self.response_metadata = {"done_reason": done_reason, "prompt_eval_count": 900, "eval_count": 300}


class ScriptedLlm:
    """Replies in order (an Exception instance is raised; GOOD_REPLY once the script is used up); records
    every prompt and every constructor's options."""
    replies: list = []
    prompts: list = []
    options: list = []

    def __init__(self, **kwargs):
        ScriptedLlm.options.append(kwargs)

    def invoke(self, prompt):
        ScriptedLlm.prompts.append(prompt)
        reply = ScriptedLlm.replies.pop(0) if ScriptedLlm.replies else Response(GOOD_REPLY)
        if isinstance(reply, Exception):
            raise reply
        return reply if isinstance(reply, Response) else Response(reply)

    @classmethod
    def reset(cls, replies=()):
        cls.replies, cls.prompts, cls.options = list(replies), [], []


class FlashcardStoreTestCase(unittest.TestCase):
    topics = TOPICS

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.db = Path(self.temp.name) / "cards.db"
        self.patches = [
            patch.object(auth_store, "DATABASE_PATH", self.db),
            patch.object(indexed_document_store, "DATABASE_PATH", self.db),
            patch.object(flashcard_store, "DATABASE_PATH", self.db),
            patch.object(indexed_document_store, "INDEXED_FILES_PATH", Path(self.temp.name) / "missing.json"),
        ]
        for item in self.patches:
            item.start()
        self.owner = auth_store.create_user("Owner", "owner-doc-cards@example.com", "long-password-a")["id"]
        self.other_owner = auth_store.create_user("Other", "other-doc-cards@example.com", "long-password-b")["id"]
        for owner in (self.owner, self.other_owner):
            indexed_document_store.upsert_indexed_document(owner, DOCUMENT_ID, {
                "hash": "hash-1", "chunks": 2, "path": DOCUMENT_ID, "topic_schema_version": 2, "topics": self.topics,
                "title": "Data Structures - Lecture 2",
            })
        ScriptedLlm.reset()

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()
        self.temp.cleanup()

    def generate(self, replies=(), chunk_source=chunks, owner=None, model_id=MODEL_ID, runtime_model=RUNTIME_MODEL,
                 target=10, **kwargs):
        """One generation with scripted replies. The fixture text is far shorter than a lecture, so the card
        target is pinned (card_target itself is tested separately); target=None keeps the real one."""
        ScriptedLlm.reset(replies)
        target_patch = (patch.object(flashcard_service, "card_target", return_value=target) if target
                        else patch.object(flashcard_service, "card_target", wraps=flashcard_service.card_target))
        with target_patch, \
             patch.object(flashcard_service, "ChatOllama", ScriptedLlm), \
             patch.object(flashcard_service, "get_document_chunks", side_effect=chunk_source), \
             patch.object(flashcard_service, "resolve_generation_model", return_value=runtime_model):
            return flashcard_service.generate_flashcards(owner or self.owner, DOCUMENT_ID, model_id=model_id, **kwargs)

    def cached(self, owner=None, **kwargs):
        """A lookup that must not generate: fails the test if the model or the chunks are touched."""
        with patch.object(flashcard_service, "ChatOllama") as llm, \
             patch.object(flashcard_service, "get_document_chunks") as retrieval, \
             patch.object(flashcard_service, "resolve_generation_model", return_value=RUNTIME_MODEL):
            result = flashcard_service.generate_flashcards(owner or self.owner, DOCUMENT_ID, model_id=MODEL_ID, **kwargs)
        llm.assert_not_called()
        retrieval.assert_not_called()
        return result
