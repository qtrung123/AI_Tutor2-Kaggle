"""Summary input: the document's own text, in source order, rebuilt from its indexed chunks (no topics)."""
import textwrap
import unittest

from langchain_core.documents import Document

from backend import summary_service
from backend.ingest import split_documents
from backend.summary_document import document_pages, repair_broken_words, split_text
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

    def test_a_nicer_boundary_never_costs_an_extra_part(self):
        # Page breaks every 5000 characters would leave more than one full part after an early cut.
        text = "\n\n".join("y" * 98 + ".\n" + "word " * 980 for _page in range(10))[:47300]
        parts = split_text(text, 24000)
        self.assertEqual((len(parts), "".join(parts)), (2, text))
        self.assertTrue(all(len(part) <= 24000 for part in parts))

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


class BrokenWordTests(unittest.TestCase):
    def test_words_the_document_also_has_intact_are_joined(self):
        text = ("The history of UNIX matters. U NIX was small. Many U NIX tools exist.\n"
                "A counter changes. The coun ter grows, and a momen t later the moment ends.\n"
                "Each program runs. This pro-\ngram, like any program, stops.")
        repaired, repairs = repair_broken_words(text)
        self.assertEqual(repairs, 5)
        self.assertEqual(repaired, (
            "The history of UNIX matters. UNIX was small. Many UNIX tools exist.\n"
            "A counter changes. The counter grows, and a moment later the moment ends.\n"
            "Each program runs. This program,\nlike any program, stops."))

    def test_real_word_pairs_terms_and_identifiers_are_never_joined(self):
        for text in (
            "A LAN connects hosts. Alan Turing used a LAN.",                        # "alan" exists, but so does LAN
            "B AND C are gates. The band is wide, and B AND C hold.",               # AND is a word of its own
            "Call the C API. The R API differs.",                                   # no "capi" in the document
            "Each thread a synchronous call. Asynchronous and synchronous I/O.",    # "a" is an article
            "The data base table. A database has data and a base.",                 # both parts are words
            "Use hash map here. HashMap is a class.",                               # only an identifier matches
            "Run file name and set file_name or filename2.",                        # identifiers are not evidence
            "A long-\nterm plan. A long-term plan.",                                # a real hyphen
            "Hệ điều hành quản lý bộ nhớ. Không gian địa chỉ.",
            "U NIX appears only broken here.",                                      # no proof: left as it is
        ):
            with self.subTest(text=text):
                self.assertEqual(repair_broken_words(text), (text, 0))

    def test_only_spacing_and_line_end_hyphens_can_change(self):
        text = "".join(_page_body("alpha", 1500)) + "\nU NIX and UNIX: x = a - b; for (i = 0; i < n; i++) { coun ter++; counter--; }"
        repaired, _repairs = repair_broken_words(text)
        self.assertEqual("".join(repaired.split()), "".join(text.split()))


class PageEdgeNoiseTests(unittest.TestCase):
    def test_book_headers_with_the_page_number_on_either_side_are_removed(self):
        pages = [(page, (f"{page + 1} THE CELL" if page % 2 else f"THE CELL {page + 1}") + f"\nFact {chr(97 + page)}.") for page in range(8)]
        cleaned, removed = drop_repeated_page_edge_lines(pages)
        self.assertEqual((removed, [text for _page, text in cleaned]), (8, [f"Fact {chr(97 + page)}." for page in range(8)]))

    def test_a_footer_printed_over_several_lines_is_kept_once(self):
        pages = [(page, f"Fact {chr(97 + page)}.\nGENETICS\n[VERSION 2]\nWWW.EXAMPLE.ORG") for page in range(6)]
        cleaned, removed = drop_repeated_page_edge_lines(pages)
        self.assertEqual(removed, 15)
        self.assertEqual([text for _page, text in cleaned][1:], [f"Fact {letter}." for letter in "bcdef"])
        self.assertEqual(cleaned[0], pages[0])

    def test_code_continued_over_a_few_slides_keeps_its_repeated_lines(self):
        pages = [(page, f"Client Code\nint fd = open(path);\nstep({chr(97 + page)});") for page in range(4)]
        pages += [(page, f"Topic {chr(97 + page)}\nOther fact {chr(97 + page)}.") for page in range(4, 16)]
        cleaned, removed = drop_repeated_page_edge_lines(pages)
        self.assertEqual(removed, 3)   # the repeated slide title only
        self.assertEqual(sum("int fd = open(path);" in text for _page, text in cleaned), 4)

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
