"""Regression tests for heading detection (TOPIC_SCHEMA_VERSION 8).

Lecture notes mix unnumbered section headings with numbered code listings, numeric table rows and short
enumerations. These must not become topics, real headings (including single-word and lowercase-connector
ones) must, and no text may fall outside every topic.
"""
import unittest

from langchain_core.documents import Document

from backend.assessment_planner import resolve_topic_evidence
from backend.ingest import add_topic_metadata, split_documents
from backend.topic_extractor import TopicExtractor

BODY = "This paragraph explains the idea in enough detail to form a real section of the lecture notes. "


def _headings(text: str) -> list[str]:
    return [heading.name for heading in TopicExtractor().detect_headings([Document(page_content=text, metadata={"page": 0})])]


def _topics(*pages: str) -> list[dict]:
    documents = [Document(page_content=page, metadata={"page": index}) for index, page in enumerate(pages)]
    return TopicExtractor().extract(documents)[0]


def _lecture_pages() -> list[str]:
    """Unnumbered sections, a numbered code listing, a numeric table row and a closing numbered list."""
    detail = "• It applies to every input size, so the argument must hold for arbitrarily large inputs too\n"
    return [
        "Course Notes: Graph Search\nThe goal of this lecture is to introduce search problems and their analysis.\n"
        f"Problem\n• A problem maps every input to a set of correct outputs\n{detail}"
        f"Algorithm\n• A procedure mapping each input to a single output\n{detail}",
        f"Correctness\n• Prove correctness by induction on the number of processed items\n{detail}"
        "Efficiency\n• Count fixed-time operations rather than measuring seconds\n"
        "• Asymptotic notation ignores constant factors and low order terms\n"
        "n 1 log n n n log n\n1000 1 ≈ 10 1000 ≈ 10,000\n",
        "Worked Example\n1 def find_pair(items):\n2 seen = set()\n3 Scan every item once\n4 for item in items: # n\n"
        "5 if item in seen: # O(1)\n6 return item\n7 seen.add(item)\n8 return None\n"
        f"How to Solve a Search Problem\n{detail}1. Reduce to a known problem\n"
        "• Use an existing data structure or algorithm\n"
        "2. Design your own algorithm\n• Brute force, divide and conquer, dynamic programming",
    ]


class NumberedHeadingTests(unittest.TestCase):
    def test_code_listing_line_numbers_are_not_headings(self):
        text = ("Worked Example\n1 def find_pair(items):\n2 seen = set()\n3 Scan every item once\n"
                "4 for item in items: # n\n5 return None\n" + BODY)
        self.assertEqual(_headings(text), ["Worked Example"])

    def test_numeric_table_rows_and_math_expressions_are_not_headings(self):
        for line in ("1000 1 ≈ 10 1000 ≈ 10,000", "2 x + 3 = 11", "3 Θ(n) per query", "12 34 56 78"):
            with self.subTest(line=line):
                self.assertEqual(_headings(f"{line}\n{BODY}"), [])

    def test_real_numbered_headings_are_kept(self):
        for line in ("1 Introduction", "2. Related Work", "3) Results", "1.1 Definitions", "4. Shortest Remaining Time(SRT)",
                     "2. Design your own (recursive) algorithm", "5. The fork() System Call"):
            with self.subTest(line=line):
                self.assertEqual(_headings(f"{line}\n{BODY}"), [line])


class UnnumberedHeadingTests(unittest.TestCase):
    def test_single_word_headings_need_structural_evidence(self):
        self.assertEqual(_headings("Correctness\n• Prove it by induction\n• Check the base case"), ["Correctness"])
        self.assertEqual(_headings(f"{BODY}\nEfficiency\nCount operations rather than measuring seconds."), ["Efficiency"])
        # Wrapped prose, lowercase words and a word followed by a lowercase continuation are not headings.
        for text in ("The model runs on every\nTuesday\nand stops on Friday.", "results\n• item one",
                     "Summary\nwhich continues the previous sentence", "Problem"):
            with self.subTest(text=text):
                self.assertEqual(_headings(text), [])

    def test_lowercase_connectors_do_not_break_title_case(self):
        self.assertEqual(_headings(f"How to Solve an Algorithms Problem\n{BODY}"), ["How to Solve an Algorithms Problem"])
        self.assertEqual(_headings(f"Introduction to the Theory of Computation\n{BODY}"),
                         ["Introduction to the Theory of Computation"])

    def test_bullet_items_and_list_or_table_columns_are_not_headings(self):
        self.assertEqual(_headings(f"• Server Socket Programming\n{BODY}"), [])
        column = "Breadth First Search\nDepth First Search\nTopological Sort Order\nShortest Path Trees\n"
        self.assertEqual(_headings(f"Graph Algorithms Overview\n{BODY}\n{column}{BODY}"), ["Graph Algorithms Overview"])


class TopicSelectionTests(unittest.TestCase):
    def test_lecture_topics_use_unnumbered_sections_not_code_or_table_rows(self):
        topics = _topics(*_lecture_pages())
        self.assertEqual([topic["name"] for topic in topics], [
            "Problem", "Algorithm", "Correctness", "Efficiency", "Worked Example", "How to Solve a Search Problem",
        ])
        self.assertEqual([sub["name"] for sub in topics[-1]["subtopics"]],
                         ["1. Reduce to a known problem", "2. Design your own algorithm"])

    def test_late_or_incoherent_numbering_does_not_hide_unnumbered_headings(self):
        page = (f"Overview of Sorting\n{BODY * 2}\nStable Sorting Methods\n{BODY * 2}\n"
                f"Closing Steps\n1. Pick a method\n{BODY * 2}\n2. Measure it\n{BODY * 2}")
        names = [topic["name"] for topic in _topics(page)]
        self.assertIn("Overview of Sorting", names)
        self.assertIn("Stable Sorting Methods", names)

    def test_coherent_numbering_still_defines_major_topics(self):
        page = f"1 Overview\n{BODY * 2}\n1.1 Scope\n{BODY * 2}\n2 Design\n{BODY * 2}\nKey Design Notes\n{BODY * 2}"
        topics = _topics(page)
        self.assertEqual([topic["name"] for topic in topics], ["1 Overview", "2 Design"])
        self.assertEqual([sub["name"] for sub in topics[1]["subtopics"]], ["Key Design Notes"])


class CoverageTests(unittest.TestCase):
    def _indexed(self, pages: list[str]) -> tuple[list[dict], list[dict], list[Document]]:
        documents = [Document(page_content=page, metadata={"page": index, "source": "notes.pdf"})
                     for index, page in enumerate(pages)]
        chunks = split_documents(documents)
        topics = add_topic_metadata(documents, chunks, [f"id_{index}" for index in range(len(chunks))], TopicExtractor())
        records = [{"content": chunk.page_content, "metadata": dict(chunk.metadata)} for chunk in chunks]
        return topics, records, documents

    def test_text_before_the_first_heading_belongs_to_the_first_topic(self):
        topics, records, _ = self._indexed(_lecture_pages())
        self.assertEqual(topics[0]["boundary"]["start"]["document_offset"], 0)
        self.assertEqual(topics[0]["start_page"], 1)
        evidence = " ".join(record["content"] for record in resolve_topic_evidence(topics[0], records))
        self.assertIn("The goal of this lecture", evidence)

    def test_topics_cover_the_whole_document_without_gaps(self):
        topics, _, documents = self._indexed(_lecture_pages())
        document_length = sum(len(document.page_content) + 1 for document in documents)
        bounds = [(topic["boundary"]["start"]["document_offset"], topic["boundary"]["end"]["document_offset"])
                  for topic in topics]
        self.assertEqual(bounds[0][0], 0)
        self.assertEqual(bounds[-1][1], document_length)
        self.assertTrue(all(end == next_start for (_, end), (next_start, _) in zip(bounds, bounds[1:])))

    def test_every_lecture_section_reaches_topic_evidence(self):
        topics, records, _ = self._indexed(_lecture_pages())
        evidence = " ".join(record["content"] for topic in topics for record in resolve_topic_evidence(topic, records))
        for phrase in ("Prove correctness by induction", "Asymptotic notation ignores", "def find_pair",
                       "Reduce to a known problem", "Design your own algorithm"):
            with self.subTest(phrase=phrase):
                self.assertIn(phrase, evidence)

    def test_trailing_heading_without_body_is_not_a_subtopic(self):
        page = (f"Data Structures Overview\n{BODY * 3}\nSorted Array Notes\n{BODY}\nBinary Heap (L08)\n"
                f"Graph Algorithms Overview\n{BODY * 3}")
        topics = _topics(page)
        self.assertNotIn("Binary Heap (L08)", [sub["name"] for topic in topics for sub in topic["subtopics"]])


if __name__ == "__main__":
    unittest.main()
