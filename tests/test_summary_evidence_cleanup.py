"""Summary input: the document's own text, in source order, rebuilt from its indexed chunks (no topics)."""
import textwrap
import unittest

from langchain_core.documents import Document

from backend import summary_service
from backend.ingest import split_documents
from backend.summary_document import document_pages, split_text
from backend.summary_noise import drop_repeated_page_edge_lines


def _page_body(label: str, size: int) -> str:
    sentences = " ".join(f"{label} fact {index} describes how the scheduler orders ready work." for index in range(size // 40))
    return "\n".join(textwrap.wrap(sentences[:size], 90))


def _chunks(pages: list[str]) -> list[dict]:
    documents = [Document(page_content=text, metadata={"page": page}) for page, text in enumerate(pages)]
    return [{"content": chunk.page_content, "metadata": {**chunk.metadata, "chunk": index}}
            for index, chunk in enumerate(split_documents(documents))]


class DocumentTextTests(unittest.TestCase):
    PAGES = [_page_body("alpha", 2600), "Short page.", _page_body("gamma", 1700)]

    def test_overlapping_chunks_rebuild_each_page_exactly_once(self):
        chunks = _chunks(self.PAGES)
        self.assertGreater(sum(len(chunk["content"]) for chunk in chunks), sum(map(len, self.PAGES)))   # overlap exists
        self.assertEqual(document_pages(chunks), list(enumerate(self.PAGES)))

    def test_chunks_without_offsets_are_joined_by_comparing_their_text(self):
        chunks = _chunks(self.PAGES)
        for chunk in chunks:
            del chunk["metadata"]["start_index"]
        rebuilt = document_pages(chunks)
        self.assertEqual([page for page, _text in rebuilt], [0, 1, 2])
        for (_page, text), original in zip(rebuilt, self.PAGES):
            self.assertEqual(text.split(), original.split())

    def test_a_second_extraction_of_a_page_with_its_own_offsets_is_not_lost(self):
        chunks = [{"content": "Native text of the page.", "metadata": {"page": 0, "start_index": 0}},
                  {"content": "Text read from a figure.", "metadata": {"page": 0, "start_index": 0}}]
        self.assertEqual(document_pages(chunks), [(0, "Native text of the page.\nText read from a figure.")])

    def test_split_is_lossless_bounded_and_prefers_line_boundaries(self):
        text = "\n\n".join(_page_body(f"page{index}", 1500) for index in range(40))
        parts = split_text(text, 24000)
        self.assertEqual("".join(parts), text)
        self.assertEqual(len(parts), 3)
        self.assertTrue(all(len(part) <= 24000 for part in parts))
        self.assertTrue(all(part.endswith("\n") for part in parts[:-1]))
        unbroken = "x" * 50001   # no boundary anywhere
        self.assertEqual("".join(split_text(unbroken, 24000)), unbroken)
        self.assertEqual(split_text("short", 24000), ["short"])

    def test_text_instructions_and_reply_fit_the_context_even_at_one_token_per_character(self):
        prompt = summary_service._notes_prompt("a-long-document-name.pdf", "x" * summary_service.SUMMARY_PART_CHARS, 1, 1)
        self.assertLessEqual(len(prompt) + summary_service.SUMMARY_OUTPUT_TOKENS, summary_service.SUMMARY_NUM_CTX)
        used = [f"Heading number {n} of an earlier part" for n in range(200)]
        later = summary_service._notes_prompt("a-long-document-name.pdf", "x" * summary_service.SUMMARY_PART_CHARS, 9, 9, used)
        self.assertLessEqual(len(later) + summary_service.SUMMARY_OUTPUT_TOKENS, summary_service.SUMMARY_NUM_CTX)
        self.assertTrue(used[0] in later and used[-1] in later)   # the first and the latest are named
        sections = [{"heading": f"Subject {n}", "groups": [("", [{"type": "paragraph", "text": "word " * 400}])]} for n in range(60)]
        overview = summary_service._overview_prompt("doc.pdf", sections)
        self.assertLessEqual(len(overview) + summary_service.SUMMARY_OUTPUT_TOKENS, summary_service.SUMMARY_NUM_CTX)
        many = summary_service._overview_prompt("doc.pdf", sections * 5)   # a very long document: 300 sections
        self.assertLessEqual(len(many) + summary_service.SUMMARY_OUTPUT_TOKENS, summary_service.SUMMARY_NUM_CTX)
        self.assertEqual(many.count("## Subject "), 300)
        self.assertTrue(all(f"## Subject {n}\n" in overview for n in range(60)))   # every section stays represented


class PageEdgeNoiseTests(unittest.TestCase):
    def test_header_with_the_page_number_is_removed_everywhere(self):
        pages = [(0, "Basics\nA queue is first in first out."), (1, "2 Lecture 1: Basics\nA stack is last in first out."),
                 (2, "3 Lecture 1: Basics\nA heap keeps the minimum on top."), (3, "4 Lecture 1: Basics\nA trie stores strings.")]
        cleaned, removed = drop_repeated_page_edge_lines(pages)
        self.assertEqual(removed, 3)
        self.assertEqual([text for _page, text in cleaned], [
            "Basics\nA queue is first in first out.", "A stack is last in first out.",
            "A heap keeps the minimum on top.", "A trie stores strings."])

    def test_identical_repeated_line_keeps_its_first_copy(self):
        pages = [(page, f"TCP is reliable\nFact {name}.") for page, name in enumerate("abc")]
        cleaned, removed = drop_repeated_page_edge_lines(pages)
        self.assertEqual(removed, 2)
        self.assertEqual([text for _page, text in cleaned], ["TCP is reliable\nFact a.", "Fact b.", "Fact c."])

    def test_numbered_headings_and_lines_inside_pages_are_kept(self):
        # "Step 1..4" advances with the page too, but it is a heading, not a page number.
        pages = [(page, f"Step {page + 1}\nExample\nDo part {name}.") for page, name in enumerate("abcd")]
        self.assertEqual(drop_repeated_page_edge_lines(pages), (pages, 0))


if __name__ == "__main__":
    unittest.main()
