"""PDF pages whose plain extraction lost the spaces get them back from layout extraction; every other page,
and every document that is already registered, keeps its text. The sample PDFs are local files (data/ is not
in Git), so those tests skip where they are missing; the rules are covered by stand-in pages everywhere."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.documents import Document

from backend import document_storage, ingest, pdf_ocr, pdf_structure, visual_enrichment

DATA = Path(__file__).resolve().parents[1] / "data"
DAMAGED = {"Embedded Systems.pdf": "Wireless Sensor Network Topology", "Uniprocessor Scheduling.pdf": "2. Round Robin (RR)",
           "VirtualMemory.pdf": "9. Cache and Buffers"}
SOUND = ("AI_Tutor_PDF_OCR_Vision_Test.pdf", "Lecture 1 - Overview of Go Language 1.pdf", "Lecture 4 - Socket Programming - TCP.pdf",
         "Lecture 5 - Socket Programming - UDP.pdf", "Socket Programming TCP 2022.pdf")
GOOD = "\n".join(["1. Paging Mechanisms", "Hardware and software designed to perform a dedicated function.",
                  "The effective access time is EAT = h * t + (1 - h) * 2t.", "The page table maps logical pages to physical frames."])
GLUED = "\n".join(line.replace(" ", "") for line in GOOD.splitlines())


def squash(text):
    return "".join(text.split())


class Loader:
    """Stands in for PyPDFLoader: the given plain text of each page."""
    texts: list = []

    def __init__(self, path, extraction_mode="plain", **_options):
        self.mode = extraction_mode

    def load(self):
        return [Document(page_content=text, metadata={"page": number, "page_label": str(number + 1)}) for number, text in enumerate(self.texts)]


class StandInPageTests(unittest.TestCase):
    def load(self, plain, layout, **options):
        """(documents, pages that were read in layout mode)."""
        read = []

        def page(number):
            def extract_text(**_options):
                read.append(number)
                if isinstance(layout[number], Exception):
                    raise layout[number]
                return layout[number]
            return SimpleNamespace(extract_text=extract_text)

        with patch.object(Loader, "texts", plain), patch.object(ingest, "PyPDFLoader", Loader), \
                patch.object(ingest, "PdfReader", return_value=SimpleNamespace(pages=[page(number) for number in range(len(plain))])):
            return ingest.load_pdf_pages(Path("x.pdf"), **options), read

    def test_only_the_damaged_page_changes_and_pages_keep_their_numbers(self):
        # The empty page is dropped before the repair, so positions and page numbers differ.
        documents, read = self.load([GOOD, "", GLUED], ["unused", "unused", GOOD.replace(" ", "   ")])
        self.assertEqual([doc.page_content for doc in documents], [GOOD, GOOD])
        self.assertEqual([doc.metadata["page"] for doc in documents], [0, 2])
        self.assertEqual(read, [2])

    def test_layout_text_that_is_not_clearly_better_is_refused(self):
        lines = GOOD.splitlines()
        for name, layout in (("other order", "\n".join(reversed(lines))), ("lost character", GOOD.replace("2t", "t")),
                             ("changed operator", GOOD.replace("+", "-")), ("still glued", GLUED),
                             ("split into letters", " ".join(squash(GOOD))), ("failure", ValueError("broken page"))):
            with self.subTest(name):
                [document], read = self.load([GLUED], [layout])
                self.assertEqual((document.page_content, read), (GLUED, [0]))

    def test_sound_pages_with_long_words_are_not_read_again(self):
        for text in (GOOD, GOOD + "\nAbstractSingletonProxyFactoryBean extends SimpleBeanFactoryAwareAspectInstanceFactory",
                     GOOD + "\nhttps://example.com/averyveryverylongaddresswithoutanybreaks", "1. Title\nDonaudampfschifffahrtsgesellschaft"):
            with self.subTest(text[-40:]):
                [document], read = self.load([text], [GOOD])
                self.assertEqual((document.page_content, read), (text, []))


class SamplePdfTests(unittest.TestCase):
    def sample(self, name):
        if not (DATA / name).exists():
            self.skipTest(f"sample PDF not available: {name}")
        return DATA / name

    def test_damaged_lectures_get_their_spaces_and_headings_back(self):
        for name, heading in DAMAGED.items():
            with self.subTest(name):
                path = self.sample(name)
                before, after = ingest.load_pdf_pages(path, restore_spaces=False), ingest.load_pdf_pages(path)
                self.assertTrue(all(ingest._has_glued_words(doc.page_content) for doc in before))
                self.assertEqual(ingest._glued_words(" ".join(doc.page_content for doc in after))[1], 0)
                # Reading order, numbers and formulas: the same characters in the same order on the same pages.
                self.assertEqual([squash(doc.page_content) for doc in after], [squash(doc.page_content) for doc in before])
                self.assertEqual([doc.metadata for doc in after], [doc.metadata for doc in before])
                names = [found.name for found in pdf_structure.detect_headings(after)]
                self.assertIn(heading, names)
                self.assertGreater(len(names), len(pdf_structure.detect_headings(before)))

    def test_sound_lectures_are_unchanged_and_not_read_again(self):
        for name in SOUND:
            with self.subTest(name):
                path = self.sample(name)
                before = ingest.load_pdf_pages(path, restore_spaces=False)
                with patch.object(ingest, "PdfReader", side_effect=AssertionError("read again")), patch("builtins.print") as printed:
                    after = ingest.load_pdf_pages(path)
                self.assertEqual(after, before)
                printed.assert_not_called()


class RegisteredDocumentTests(unittest.TestCase):
    """Through index_files(): chunk ids are hash + position, so a registered document must keep its text."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "lecture.pdf"
        self.path.write_bytes(b"%PDF-1.4 stand-in")
        self.hash = ingest.calculate_file_hash(self.path)
        self.page = lambda text: [Document(page_content=text, metadata={"page": 0})]
        self.old, self.new = GLUED * 20, GOOD * 20
        self.counts = [len(ingest.split_documents(self.page(text))) for text in (self.old, self.new)]
        self.assertNotEqual(*self.counts)

    def index(self, registered, has_vectors=False):
        """The text of the chunks index_files() writes, with their ids."""
        written = []
        store = SimpleNamespace(add_documents=lambda documents, ids: written.extend(zip(ids, documents)), delete=lambda ids: None,
                                get=lambda **_options: {"ids": ["kept"] if has_vectors else []})
        with patch.object(ingest, "get_vectorstore", return_value=store), patch.object(ingest, "migrate_legacy_vector_ownership"), \
                patch.object(ingest, "load_indexed_files", return_value=registered), patch.object(ingest, "upsert_indexed_document"), \
                patch.object(document_storage, "durable_storage_enabled", return_value=False), patch.object(visual_enrichment, "schedule"), \
                patch.object(pdf_ocr, "recover_scanned_pages", side_effect=lambda path, documents, owner, file_hash: documents), \
                patch.object(ingest, "load_pdf_pages", side_effect=lambda path, restore=True: self.page(self.new if restore else self.old)):
            ingest.index_files([self.path], "owner")
        return [vector_id for vector_id, _chunk in written], squash(" ".join(chunk.page_content for _id, chunk in written)), \
            any(" designed to perform " in chunk.page_content for _id, chunk in written)

    def registered(self, chunks, file_hash=None):
        return {"lecture.pdf": {"hash": file_hash or self.hash, "chunks": chunks}}

    def test_a_new_upload_and_changed_content_get_the_restored_text(self):
        for registered in ({}, self.registered(self.counts[0], "another-hash")):
            ids, _text, restored = self.index(registered)
            self.assertTrue(restored)
            self.assertEqual(ids, [f"owner_{self.hash}_{number}" for number in range(self.counts[1])])

    def test_an_indexed_document_is_skipped(self):
        self.assertEqual(self.index(self.registered(self.counts[0]), has_vectors=True)[0], [])

    def test_the_same_file_under_another_name_keeps_the_text_of_the_shared_chunk_ids(self):
        registered = {"first-name.pdf": {"hash": self.hash, "chunks": self.counts[0]}}
        ids, _text, restored = self.index(registered)
        self.assertEqual((restored, len(ids)), (False, self.counts[0]))

    def test_a_document_whose_vectors_were_lost_is_rebuilt_as_it_was(self):
        for chunks, expected, count in ((self.counts[0], False, self.counts[0]), (self.counts[1], True, self.counts[1]),
                                        (9999, False, self.counts[0])):
            with self.subTest(chunks=chunks):
                ids, _text, restored = self.index(self.registered(chunks))
                self.assertEqual((restored, len(ids)), (expected, count))


if __name__ == "__main__":
    unittest.main()
