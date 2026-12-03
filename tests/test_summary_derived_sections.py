"""Regression tests for per-topic derived subsections (SUMMARY_VERSION v6).

A topic without extracted subtopics but with enough evidence gets subsections derived from its evidence,
also in a multi-topic document; topics with subtopics keep the required-subtopic contract and short topics
keep a single overview note.
"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend import auth_store, indexed_document_store, summary_service, summary_store

LONG = ("Round robin scheduling gives each ready process a fixed time quantum in turn. "
        "A preempted process returns to the tail of the ready queue. "
        "Shortest job first picks the process with the smallest estimated burst and minimizes average waiting time. "
        "Worked example: three processes with bursts of 6, 3 and 1 milliseconds finish in the order 1, 3, 6. ") * 3
# A short study topic (not administrative: since v7 a terms-of-use page gets no notes at all).
SHORT = "A semaphore is an integer counter that processes use to signal each other."
SUBTOPIC_TEXT = "Paging divides memory into fixed frames and maps virtual pages to physical frames."


def _chunk(text: str, chunk_id: str) -> dict:
    return {"content": text, "metadata": {"chunk_id": chunk_id, "page": 0}}


TOPICS = [
    {"topic_id": "topic_paging", "name": "Paging", "boundary": {"start": {}, "end": {}},
     "subtopics": [{"subtopic_id": "sub_frames", "name": "Frames", "boundary": {"start": {}, "end": {}}}]},
    {"topic_id": "topic_sched", "name": "Scheduling Policies", "boundary": {"start": {}, "end": {}}, "subtopics": []},
    {"topic_id": "topic_terms", "name": "Semaphores", "boundary": {"start": {}, "end": {}}, "subtopics": []},
]
EVIDENCE = {
    "topic_paging": [_chunk(SUBTOPIC_TEXT, "c1")],
    "topic_sched": [_chunk(LONG, "c2")],
    "topic_terms": [_chunk(SHORT, "c3")],
}


def _section(heading=None, subtopic_id=None, text=""):
    identity = {"heading": heading} if heading else {"subtopic_id": subtopic_id}
    return {**identity, "content_type": "paragraph", "paragraph": text, "bullets": [], "table": {"headers": [], "rows": []}}


class FakeResponse:
    def __init__(self, content):
        self.content, self.usage_metadata, self.response_metadata = content, {}, {}


class FakeLlm:
    responses: list = []
    prompts: list = []

    def __init__(self, **_kwargs):
        pass

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return self.responses.pop(0)


class DerivedSectionFlagsTests(unittest.TestCase):
    def test_flags_are_decided_per_topic(self):
        evidence = [(topic, EVIDENCE[topic["topic_id"]]) for topic in TOPICS]
        self.assertGreaterEqual(len(LONG), summary_service.MIN_DERIVED_SECTION_EVIDENCE_CHARS)
        self.assertEqual(summary_service._derive_flags(evidence), [False, True, False])

    def test_the_only_topic_of_an_unstructured_document_still_derives_even_when_short(self):
        overview = {"topic_id": "topic_document_overview", "name": "Document Overview", "subtopics": []}
        self.assertEqual(summary_service._derive_flags([(overview, [_chunk(SHORT, "c1")])]), [True])

    def test_mixed_batch_prompt_marks_each_block_and_offers_both_identities(self):
        evidence = [(topic, EVIDENCE[topic["topic_id"]]) for topic in TOPICS]
        prompt = summary_service._topic_prompt("notes.pdf", evidence)
        blocks = {block.split("\n", 1)[0]: block for block in prompt.split("TOPIC_ID: ")[1:]}
        self.assertIn('REQUIRED_SUBTOPICS_IN_ORDER: [{"subtopic_id": "sub_frames"', blocks["topic_paging"])
        self.assertIn(f"SUBSECTIONS: {summary_service.DERIVE_SECTIONS_MARKER}", blocks["topic_sched"])
        self.assertIn("REQUIRED_SUBTOPICS_IN_ORDER: []", blocks["topic_terms"])
        self.assertEqual(prompt.count("A topic block marked SUBSECTIONS: DERIVE_FROM_EVIDENCE"), 1)
        self.assertIn('"subtopic_id":"exact id, only in a REQUIRED_SUBTOPICS_IN_ORDER block"', prompt)
        self.assertIn('"heading":"short evidence-based heading, only in a SUBSECTIONS: DERIVE_FROM_EVIDENCE block"', prompt)

    def test_structured_batch_without_derived_topics_is_unchanged(self):
        evidence = [(TOPICS[0], EVIDENCE["topic_paging"]), (TOPICS[2], EVIDENCE["topic_terms"])]
        prompt = summary_service._topic_prompt("notes.pdf", evidence)
        self.assertNotIn(summary_service.DERIVE_SECTIONS_MARKER, prompt)
        self.assertIn('{"subtopic_id":"exact id","content_type"', prompt)

    def test_batches_carry_each_topics_flag(self):
        evidence = [(topic, EVIDENCE[topic["topic_id"]]) for topic in TOPICS]
        batches, prompt_evidence, _sampled = summary_service._topic_batches("notes.pdf", evidence, [False, True, False])
        self.assertEqual(batches, [[0, 1, 2]])
        self.assertEqual(prompt_evidence, evidence)


class DerivedSectionGenerationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        db = Path(self.temp.name) / "summary.db"
        self.patches = [
            patch.object(auth_store, "DATABASE_PATH", db),
            patch.object(indexed_document_store, "DATABASE_PATH", db),
            patch.object(summary_store, "DATABASE_PATH", db),
            patch.object(indexed_document_store, "INDEXED_FILES_PATH", Path(self.temp.name) / "missing.json"),
        ]
        for item in self.patches:
            item.start()
        self.owner = auth_store.create_user("Alice", "alice-derived@example.com", "long-password-a")["id"]
        indexed_document_store.upsert_indexed_document(self.owner, "notes.pdf", {
            "hash": "hash-1", "chunks": 3, "path": "notes.pdf", "topic_schema_version": 8, "topics": TOPICS,
        })

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()
        self.temp.cleanup()

    def generate(self, topic_reply: dict) -> tuple[dict, list[str]]:
        FakeLlm.responses = [
            FakeResponse(json.dumps(topic_reply)),
            FakeResponse('{"overview":"Grounded overview.","key_takeaways":["One","Two","Three","Four"]}'),
        ]
        FakeLlm.prompts = []
        with patch.object(summary_service, "_summary_topic_evidence", side_effect=lambda _d, t, _o: EVIDENCE[t["topic_id"]]), \
             patch.object(summary_service, "ChatOllama", FakeLlm), \
             patch.object(summary_service, "resolve_generation_model", return_value="runtime-model"):
            result = summary_service.generate_document_summary(self.owner, "notes.pdf", regenerate=True)
        return result, list(FakeLlm.prompts)

    def test_multi_topic_document_derives_only_for_the_long_topic_without_subtopics(self):
        overview = "Scheduling policies decide which ready process runs next."
        reply = {"topics": [
            {"topic_id": "topic_paging", "overview": "Paging maps virtual pages to physical frames.",
             "subsections": [_section(subtopic_id="sub_frames", text="Memory is divided into fixed frames.")]},
            {"topic_id": "topic_sched", "overview": overview, "subsections": [
                _section("Round Robin", text="Each ready process gets a fixed time quantum in turn and returns to the tail of the queue."),
                _section("Shortest Job First", text="The process with the smallest estimated burst runs first, minimizing average waiting time."),
                _section("Neural Networks", text="Neurons learn weights by gradient descent."),            # not in the evidence
                _section("Scheduling Policies Overview", text=overview),                                  # repeats the overview
                _section("Round Robin Again", text="Each ready process gets a fixed time quantum in turn and returns to the tail of the queue."),
                _section("Worked Example", text="Bursts of 6, 3 and 1 milliseconds finish in the order 1, 3, 6."),
            ]},
            {"topic_id": "topic_terms", "overview": "A semaphore is an integer counter used for signalling.",
             "subsections": [_section("Terms", text="Materials are online.")]},   # short topic: derived headings ignored
        ]}
        result, prompts = self.generate(reply)
        by_id = {item["topic_id"]: item for item in result["topic_summaries"]}
        self.assertEqual([item["topic_id"] for item in result["topic_summaries"]], ["topic_paging", "topic_sched", "topic_terms"])
        self.assertEqual([(s["subtopic_id"], s["subtopic_name"]) for s in by_id["topic_paging"]["subsections"]],
                         [("sub_frames", "Frames")])
        self.assertEqual([(s["subtopic_id"], s["subtopic_name"]) for s in by_id["topic_sched"]["subsections"]], [
            ("topic_sched_section_1", "Round Robin"),
            ("topic_sched_section_2", "Shortest Job First"),
            ("topic_sched_section_3", "Worked Example"),
        ])
        self.assertEqual(by_id["topic_terms"]["subsections"], [])
        self.assertIn(f"SUBSECTIONS: {summary_service.DERIVE_SECTIONS_MARKER}", prompts[0])
        self.assertEqual(result["summary_version"], summary_service.SUMMARY_VERSION)

    def test_long_topic_may_still_return_only_an_overview(self):
        reply = {"topics": [
            {"topic_id": "topic_paging", "overview": "Paging maps virtual pages to physical frames.", "subsections": []},
            {"topic_id": "topic_sched", "overview": "Round robin and shortest job first schedule ready processes.",
             "subsections": []},
            {"topic_id": "topic_terms", "overview": "A semaphore is an integer counter used for signalling.", "subsections": []},
        ]}
        result, _prompts = self.generate(reply)
        self.assertEqual([item["subsections"] for item in result["topic_summaries"]], [[], [], []])


if __name__ == "__main__":
    unittest.main()
