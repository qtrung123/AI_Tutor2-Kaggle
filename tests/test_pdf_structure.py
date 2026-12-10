"""Heading detection used by PDF ingestion (backend.pdf_structure) to decide whether a document's
plain text layer has a reliable structure.

Lecture notes mix unnumbered section headings with numbered code listings, numeric table rows and short
enumerations. These must not be detected as headings; real headings (including single-word and
lowercase-connector ones) must.
"""
import unittest

from langchain_core.documents import Document

from backend.pdf_structure import detect_headings

BODY = "This paragraph explains the idea in enough detail to form a real section of the lecture notes. "


def _headings(text: str) -> list[str]:
    return [heading.name for heading in detect_headings([Document(page_content=text, metadata={"page": 0})])]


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


if __name__ == "__main__":
    unittest.main()
