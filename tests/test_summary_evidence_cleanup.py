"""Regression tests for Summary v7 evidence cleanup and note structure (generic, no document-specific rules).

- Running headers/footers repeated on page edges are removed; an identical repeated line keeps one copy.
- Administrative-only topics (title/licence pages) get no notes; administrative-only subtopics (a footer
  or URL detected as a heading) stop being required subsections.
- A topic with subtopics and substantial TOPIC_LEVEL evidence is asked for a complete overview note.
- At most SUMMARY_DERIVED_TOPICS_PER_CALL derived-section topics per call.
- A derived heading needs at least half of its words grounded in the evidence.
"""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend import auth_store, indexed_document_store, summary_noise, summary_service, summary_store


def _piece(text, page, start, subtopic_id=""):
    return {"content": text, "metadata": {"chunk_id": f"c{page}_{start}", "page": page, "evidence_char_start": start,
                                          "subtopic_id": subtopic_id, "evidence_subtopic_id": subtopic_id}}


def _topic(topic_id, name, subtopics=()):
    return {"topic_id": topic_id, "name": name, "boundary": {"start": {}, "end": {}},
            "subtopics": [{"subtopic_id": sid, "name": sname, "boundary": {}} for sid, sname in subtopics]}


def _texts(evidence):
    return ["\n".join(piece["content"] for piece in chunks) for _topic, chunks in evidence]


class PageEdgeNoiseTests(unittest.TestCase):
    def test_numbered_running_header_is_removed_from_every_page(self):
        evidence = [(_topic("t1", "Intro"), [
            _piece("Intro\nA queue is first in first out.", 0, 0),
            _piece("2 Lecture 1: Basics\nA stack is last in first out.", 1, 0),
            _piece("3 Lecture 1: Basics\nA heap keeps the minimum on top.", 2, 0),
            _piece("4 Lecture 1: Basics\nA trie stores strings by prefix.", 3, 0),
        ])]
        cleaned, removed = summary_noise.drop_repeated_page_edge_lines(evidence)
        self.assertEqual(removed, 3)
        text = _texts(cleaned)[0]
        self.assertNotIn("Lecture 1: Basics", text)
        for fact in ("first in first out", "last in first out", "minimum on top", "by prefix"):
            self.assertIn(fact, text)

    def test_identical_repeated_line_keeps_its_first_copy(self):
        # A slide title or statement repeated on every slide: the fact survives once.
        evidence = [(_topic("t1", "Transport"), [_piece("TCP is reliable\nIt retransmits lost segments.", 0, 0)]),
                    (_topic("t2", "Flow"), [_piece("TCP is reliable\nA window limits unacknowledged data.", 1, 0),
                                            _piece("TCP is reliable\nAcknowledgements are cumulative.", 2, 0)])]
        cleaned, removed = summary_noise.drop_repeated_page_edge_lines(evidence)
        self.assertEqual(removed, 2)
        self.assertEqual(sum(text.count("TCP is reliable") for text in _texts(cleaned)), 1)
        self.assertIn("retransmits lost segments", _texts(cleaned)[0])

    def test_lines_repeated_on_fewer_pages_or_inside_a_page_are_kept(self):
        evidence = [(_topic("t1", "Sorting"), [
            _piece("Merge sort\nMerge sort splits the list.\nExample\nIt merges sorted halves.", 0, 0),
            _piece("Merge sort\nIt runs in O(n log n) time.\nExample\nThe end.", 1, 0),
            _piece("Quick sort\nExample\nIt partitions around a pivot.", 2, 0),
        ])]
        cleaned, removed = summary_noise.drop_repeated_page_edge_lines(evidence)
        self.assertEqual(removed, 0)
        self.assertEqual(cleaned, evidence)

    def test_bare_page_numbers_are_removed(self):
        evidence = [(_topic("t1", "Ports"), [_piece(f"{page + 1}\nPort fact number {chr(65 + page)}.", page, 0)
                                             for page in range(4)])]
        cleaned, removed = summary_noise.drop_repeated_page_edge_lines(evidence)
        self.assertEqual(removed, 4)
        self.assertEqual(_texts(cleaned)[0].splitlines()[0], "Port fact number A.")


class AdministrativeEvidenceTests(unittest.TestCase):
    def test_licence_page_topic_is_skipped_and_study_topics_are_kept(self):
        evidence = [
            (_topic("title", "Institute of Computing"), [_piece(
                "Institute of Computing\nInstructors: A. Author\nThe goal of this class is to teach problem solving.", 0, 0)]),
            (_topic("graphs", "Graphs"), [_piece("Graphs\nA graph is a set of vertices and edges.", 0, 200)]),
            (_topic("licence", "Course 101"), [_piece(
                "Course 101\nSpring 2020\nFor information about citing these materials, visit: https://example.org/terms", 1, 0)]),
        ]
        prepared, stats = summary_service._prepared_evidence(evidence)
        self.assertEqual([topic["topic_id"] for topic, _chunks in prepared], ["title", "graphs"])
        self.assertEqual(stats["administrative_topics_skipped"], ["licence"])

    def test_short_study_topic_without_administrative_markers_is_kept(self):
        evidence = [(_topic("a", "TCP"), [_piece("TCP\nTCP is reliable.", 0, 0)]),
                    (_topic("b", "UDP"), [_piece("UDP\nUDP is connectionless.", 1, 0)])]
        prepared, stats = summary_service._prepared_evidence(evidence)
        self.assertEqual(len(prepared), 2)
        self.assertEqual(stats["administrative_topics_skipped"], [])

    def test_document_made_only_of_administrative_topics_keeps_them(self):
        evidence = [(_topic("licence", "Notes"), [_piece("Notes\nCopyright 2020. All rights reserved.", 0, 0)])]
        prepared, stats = summary_service._prepared_evidence(evidence)
        self.assertEqual(len(prepared), 1)
        self.assertEqual(stats["administrative_topics_skipped"], [])

    def test_footer_detected_as_subtopic_is_demoted_to_topic_level_text(self):
        topic = _topic("design", "Algorithm Design", [("s_paradigms", "Paradigms"), ("s_footer", "Open Course Site")])
        evidence = [(topic, [
            _piece("Algorithm Design\nDesign your own algorithm.", 0, 0),
            _piece("Paradigms\nBrute force, divide and conquer, and greedy methods.", 0, 40, "s_paradigms"),
            _piece("OpenCourseSite\nhttps://courses.example.org", 1, 0, "s_footer"),
        ])]
        prepared, stats = summary_service._prepared_evidence(evidence)
        kept_topic, chunks = prepared[0]
        self.assertEqual([item["subtopic_id"] for item in kept_topic["subtopics"]], ["s_paradigms"])
        self.assertEqual(stats["administrative_subtopics_demoted"], ["s_footer"])
        self.assertEqual([piece["metadata"]["subtopic_id"] for piece in chunks], ["", "s_paradigms", ""])
        self.assertEqual(len(chunks), 3)   # the text stays in the evidence; only the required heading goes
        prompt = summary_service._topic_prompt("doc.pdf", prepared)
        self.assertNotIn("Open Course Site", prompt.split("DOCUMENT:", 1)[1])
        self.assertEqual(topic["subtopics"][1]["subtopic_id"], "s_footer")   # the stored topic is not mutated


class OverviewScopeTests(unittest.TestCase):
    SUBTOPICS = [("s1", "Preemption")]
    LONG_TOPIC_LEVEL = ("Priorities are recomputed every second from recent processor usage and a base value. "
                        "Processes in lower queues run only when higher queues are empty. ") * 2

    def block(self, topic, chunks, derive=None):
        return summary_service._topic_prompt("doc.pdf", [(topic, chunks)], derive).split("DOCUMENT:", 1)[1]

    def test_topic_with_substantial_topic_level_text_asks_for_a_complete_overview(self):
        topic = _topic("unix", "UNIX Scheduling", self.SUBTOPICS)
        chunks = [_piece("UNIX Scheduling\n" + self.LONG_TOPIC_LEVEL, 0, 0),
                  _piece("Preemption\nA running process is preempted after its time slice.", 0, 300, "s1")]
        self.assertIn(f"OVERVIEW: {summary_service.COMPLETE_OVERVIEW_MARKER}", self.block(topic, chunks))

    def test_heading_only_topic_level_text_keeps_the_brief_overview(self):
        topic = _topic("unix", "UNIX Scheduling", self.SUBTOPICS)
        chunks = [_piece("UNIX Scheduling", 0, 0),
                  _piece("Preemption\n" + self.LONG_TOPIC_LEVEL, 0, 20, "s1")]
        self.assertNotIn("OVERVIEW:", self.block(topic, chunks))

    def test_topics_without_subtopics_get_no_marker(self):
        topic = _topic("plain", "Scheduling")
        chunks = [_piece("Scheduling\n" + self.LONG_TOPIC_LEVEL, 0, 0)]
        self.assertNotIn("OVERVIEW:", self.block(topic, chunks, False))
        self.assertNotIn("OVERVIEW:", self.block(topic, chunks, True))

    def test_prompt_explains_the_marker(self):
        prompt = summary_service._topic_prompt("doc.pdf", [(_topic("plain", "X"), [_piece("X\ntext", 0, 0)])], False)
        self.assertIn(f"A block marked OVERVIEW: {summary_service.COMPLETE_OVERVIEW_MARKER} has substantial TOPIC_LEVEL", prompt)


class BatchingAndGroundingTests(unittest.TestCase):
    def test_a_call_carries_at_most_two_derived_topics(self):
        evidence = [(_topic(f"t{index}", f"Topic {index}"), [_piece(f"Topic {index}\nShort fact {index}.", index, 0)])
                    for index in range(6)]
        flags = [True, True, True, False, True, False]
        batches, _prompt_evidence, _sampled = summary_service._topic_batches("doc.pdf", evidence, flags)
        for batch in batches:
            self.assertLessEqual(sum(flags[index] for index in batch), summary_service.SUMMARY_DERIVED_TOPICS_PER_CALL)
            self.assertLessEqual(len(batch), summary_service.SUMMARY_TOPICS_PER_CALL)
        self.assertEqual(batches, [[0, 1], [2, 3, 4, 5]])   # a third derived topic starts a new call
        self.assertEqual([index for batch in batches for index in batch], list(range(6)))

    def test_derived_heading_needs_half_of_its_words_from_the_evidence(self):
        evidence = "Round robin gives each ready process a fixed time quantum."
        raw = [{"heading": "Quantum Computing Hardware", "content_type": "paragraph", "paragraph": "x"},   # 1 of 3
               {"heading": "Round Robin Quantum", "content_type": "paragraph", "paragraph": "y"}]          # 3 of 3
        bound = summary_service._bind_derived_sections(raw, evidence)
        self.assertEqual([subtopic["name"] for subtopic, _item in bound], ["Round Robin Quantum"])


class FakeResponse:
    def __init__(self, content):
        self.content, self.usage_metadata, self.response_metadata = content, {}, {}


class FakeLlm:
    prompts: list = []

    def __init__(self, **_kwargs):
        pass

    def invoke(self, prompt):
        FakeLlm.prompts.append(prompt)
        if "END_TOPIC" not in prompt:
            return FakeResponse('{"overview":"Graphs and trees.","key_takeaways":["One","Two","Three","Four"]}')
        ids = [line.split(":", 1)[1].strip() for line in prompt.splitlines() if line.startswith("TOPIC_ID:")]
        return FakeResponse(json.dumps({"topics": [
            {"topic_id": topic_id, "overview": "A graph is a set of vertices and edges; a tree is a connected acyclic graph.",
             "subsections": []} for topic_id in ids]}))


class SummaryCleanupGenerationTests(unittest.TestCase):
    TOPICS = [_topic("graphs", "Graphs"), _topic("trees", "Trees"), _topic("licence", "Course 101")]
    EVIDENCE = {
        "graphs": [_piece("Graphs\nA graph is a set of vertices and edges.", 0, 0),
                   _piece("1 Lecture: Graphs\nEdges may be directed.", 1, 0)],
        "trees": [_piece("2 Lecture: Graphs\nTrees\nA tree is a connected acyclic graph.", 2, 0),
                  _piece("3 Lecture: Graphs\nA tree with n vertices has n - 1 edges.", 3, 0)],
        "licence": [_piece("Course 101\nSpring 2020\nTerms of Use: https://example.org/terms", 4, 0)],
    }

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
        self.owner = auth_store.create_user("Erin", "erin-cleanup@example.com", "long-password-e")["id"]
        indexed_document_store.upsert_indexed_document(self.owner, "graphs.pdf", {
            "hash": "hash-1", "chunks": 5, "path": "graphs.pdf", "topic_schema_version": 8, "topics": self.TOPICS,
        })

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()
        self.temp.cleanup()

    def test_generation_skips_the_licence_topic_and_running_headers(self):
        FakeLlm.prompts = []
        with patch.object(summary_service, "_summary_topic_evidence", side_effect=lambda _d, t, _o: self.EVIDENCE[t["topic_id"]]), \
             patch.object(summary_service, "ChatOllama", FakeLlm), \
             patch.object(summary_service, "resolve_generation_model", return_value="runtime-model"):
            result = summary_service.generate_document_summary(self.owner, "graphs.pdf", regenerate=True)
        self.assertEqual([item["topic_id"] for item in result["topic_summaries"]], ["graphs", "trees"])
        self.assertEqual(result["summary_version"], summary_service.SUMMARY_VERSION)
        self.assertEqual(result["metrics"]["administrative_topics_skipped"], ["licence"])
        self.assertEqual(result["metrics"]["page_noise_lines_removed"], 3)
        topic_prompt = FakeLlm.prompts[0]
        self.assertNotIn("Lecture: Graphs", topic_prompt)
        self.assertNotIn("Terms of Use", topic_prompt.split("DOCUMENT:", 1)[1])
        for fact in ("vertices and edges", "Edges may be directed", "connected acyclic graph", "n - 1 edges"):
            self.assertIn(fact, topic_prompt)

    def test_version_is_bumped_so_v6_summaries_are_regenerated(self):
        self.assertNotEqual(summary_service.SUMMARY_VERSION, "full_document_summary_v6_per_topic_derived_sections")
        self.assertNotIn("full_document_summary_v6_per_topic_derived_sections",
                         summary_service.accepted_summary_versions(self.TOPICS))


if __name__ == "__main__":
    unittest.main()
