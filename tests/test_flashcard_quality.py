"""Card quality of document-based Flashcards (FLASHCARD_VERSION v4): what a saved card must satisfy (one
question, a concise answer, numbers and wording found in the text, no vague or administrative cards) and
duplicate / near-duplicate handling that still keeps distinct operations and complexities apart.

Replaces the topic-based v3 checks (administrative-only topics, per-topic evidence and provenance): cards
are no longer generated per topic."""

import unittest

from backend import flashcard_service
from flashcard_fixtures import GOOD_REPLY, PAGES, FlashcardStoreTestCase, ScriptedLlm

TEXT = "\n".join(text for *_rest, text in PAGES)
WORDS = flashcard_service._words(TEXT)


def problem(front, back, language="auto", text=TEXT):
    return flashcard_service.card_problem(front, back, text, WORDS, language)


class CardValidationTests(unittest.TestCase):
    def test_a_good_card_passes(self):
        self.assertEqual(problem("What does extract-min cost in a binary heap?",
                                 "Extract-min sifts the swapped root down, which costs O(log n)."), "")
        self.assertEqual(problem("What is the amortized cost of append in a dynamic array?", "O(1) amortized."), "")

    def test_rejections(self):
        cases = {
            "multiple_questions": ("What is a heap? How is it stored?", "A complete binary tree stored in an array."),
            "vague": ("What does the above example show?", "Doubling the buffer makes copies rare."),
            "unsupported_number": ("How many children does a heap node have?", "A heap node has exactly 3 children."),
            "ungrounded": ("Who invented the binary heap?", "Williams invented heaps for heapsort sorting in sixty-four."),
            "too_long": ("What is a dynamic array?", " ".join(["element"] * 80)),
            "restates_front": ("Is append O(1) amortized?", "O(1) amortized"),
            "empty": ("What is a heap?", ""),
            "unsafe": ("Where are the lecture slides published?", "They are published at https://example.com/slides."),
            "language": ("What is a binary heap?", "Đây là một cây nhị phân hoàn chỉnh được lưu trong mảng."),
        }
        for reason, (front, back) in cases.items():
            with self.subTest(reason=reason):
                self.assertEqual(problem(front, back), reason)

    def test_vague_fronts_need_their_own_subject(self):
        for front in ("What does this slide define?", "What is shown in the following figure?",
                      "What does the lecture say in this lecture about heaps?", "Define it."):
            with self.subTest(front=front):
                self.assertEqual(problem(front, "A binary heap is a complete binary tree."), "vague")

    def test_numbers_must_come_from_the_text_the_model_read(self):
        heap_text = PAGES[1][3]
        self.assertEqual(problem("What does insert cost in a binary heap?", "O(log n).", text=heap_text), "")
        self.assertEqual(problem("What is the amortized cost of append?", "O(1) amortized.", text=heap_text),
                         "unsupported_number")

    def test_paraphrase_is_allowed_but_invented_content_is_not(self):
        self.assertEqual(problem("Why is appending to a dynamic array cheap on average?",
                                 "Because doubling the buffer makes copying rare."), "")
        self.assertEqual(problem("Why are heaps used by operating systems?",
                                 "Operating systems schedule processes with priority queues implemented as heaps "
                                 "because kernels require fairness guarantees."), "ungrounded")

    def test_requested_language_is_enforced(self):
        self.assertEqual(problem("What is stored in a binary heap array?", "A complete binary tree.", "vietnamese"),
                         "language")


class FalsePositiveTests(unittest.TestCase):
    """Valid technical and Vietnamese cards that the filters must not reject."""
    VI_TEXT = ("Ngăn xếp (stack) hoạt động theo nguyên tắc LIFO. Thao tác push thêm phần tử vào đỉnh ngăn xếp với "
               "độ phức tạp O(1) trong mọi trường hợp. Thao tác pop lấy phần tử ở đỉnh ra với độ phức tạp O(1) "
               "trong mọi trường hợp. Các thuật toán sắp xếp O(n log n) gồm heap sort và merge sort.")

    def vi_problem(self, front, back, language="auto"):
        return flashcard_service.card_problem(front, back, self.VI_TEXT, flashcard_service._words(self.VI_TEXT), language)

    def test_vietnamese_card_with_an_english_technical_answer_is_kept(self):
        for language in ("auto", "vietnamese"):
            with self.subTest(language=language):
                self.assertEqual(self.vi_problem("Thuật toán sắp xếp nào có độ phức tạp O(n log n)?",
                                                 "Heap sort, merge sort", language), "")
                self.assertEqual(self.vi_problem("Độ phức tạp của thao tác push trên ngăn xếp là gì?",
                                                 "O(1) amortized time", language), "")
                self.assertEqual(self.vi_problem("Ngăn xếp hoạt động theo nguyên tắc nào?", "LIFO", language), "")

    def test_vietnamese_answers_paraphrasing_the_text_are_grounded(self):
        self.assertEqual(self.vi_problem("Thao tác pop làm gì trên ngăn xếp?",
                                         "Thao tác pop lấy phần tử ở đỉnh ngăn xếp ra, với độ phức tạp O(1)."), "")

    def test_an_english_sentence_answering_a_vietnamese_question_is_still_a_translation_pair(self):
        self.assertEqual(self.vi_problem("Ngăn xếp hoạt động theo nguyên tắc nào?",
                                         "The stack works by the LIFO principle."), "language")

    def test_technical_answers_are_kept(self):
        for front, back in (
                ("Define a min-heap.", "A binary heap where every parent is smaller than or equal to its children."),
                ("What does insert cost in a binary heap?", "O(log n)"),
                ("What is the worst-case cost of a single append?", "O(n), when the buffer is copied."),
                ("Which operation sifts the swapped root down?", "Extract-min")):
            with self.subTest(front=front):
                self.assertEqual(problem(front, back), "")

    def test_vietnamese_answers_differing_only_in_the_operation_are_not_duplicates(self):
        kept = [{"front": "Độ phức tạp của thao tác push trên ngăn xếp là gì?",
                 "back": "Thao tác push trên ngăn xếp có độ phức tạp O(1) trong mọi trường hợp."}]
        self.assertFalse(flashcard_service.is_duplicate(
            {"front": "Độ phức tạp của thao tác pop trên ngăn xếp là gì?",
             "back": "Thao tác pop trên ngăn xếp có độ phức tạp O(1) trong mọi trường hợp."}, kept))
        self.assertTrue(flashcard_service.is_duplicate(
            {"front": "Thao tác push trên ngăn xếp tốn bao nhiêu thời gian?",
             "back": "Thao tác push trên ngăn xếp có độ phức tạp O(1) trong mọi trường hợp."}, kept))

    def test_english_answers_differing_only_in_the_operation_are_not_duplicates(self):
        kept = [{"front": "What does push cost on an array-backed stack in every case?",
                 "back": "Push on an array-backed stack takes O(1) time in every case without resizing."}]
        self.assertFalse(flashcard_service.is_duplicate(
            {"front": "What does pop cost on an array-backed stack in every case?",
             "back": "Pop on an array-backed stack takes O(1) time in every case without resizing."}, kept))


class DuplicateTests(unittest.TestCase):
    KEPT = [{"front": "What is the amortized cost of append in a dynamic array?",
             "back": "Append is O(1) amortized because doubling makes copies rare."}]

    def test_the_same_question_is_a_duplicate_whatever_its_wording_details(self):
        for front in ("what is the AMORTIZED cost of append in a dynamic array",
                      "What is the amortized cost of an append to a dynamic array?",
                      "In a dynamic array, what is the amortized cost of append?"):
            with self.subTest(front=front):
                self.assertTrue(flashcard_service.is_duplicate({"front": front, "back": "Something else."}, self.KEPT))

    def test_a_repeated_substantial_answer_is_a_duplicate(self):
        self.assertTrue(flashcard_service.is_duplicate(
            {"front": "Why is appending to a dynamic array cheap on average?",
             "back": "Appending is O(1) amortized because doubling makes copies rare."}, self.KEPT))

    def test_different_questions_about_one_subject_are_kept(self):
        self.assertFalse(flashcard_service.is_duplicate(
            {"front": "What is the worst-case cost of a single append in a dynamic array?",
             "back": "A single append costs O(n) when the whole buffer is copied."}, self.KEPT))
        bst = [{"front": "What is the worst-case time complexity of search in a binary search tree?",
                "back": "O(h), where h is the height of the tree."}]
        self.assertFalse(flashcard_service.is_duplicate(
            {"front": "What is the worst-case time complexity of insert in a binary search tree?",
             "back": "O(h), where h is the height of the tree."}, bst))
        self.assertFalse(flashcard_service.is_duplicate(
            {"front": "What is a complete binary tree?", "back": "Every level is full except possibly the last."},
            [{"front": "What is the complexity of a binary tree search?", "back": "O(h)."}]))


class SavedCardQualityTests(FlashcardStoreTestCase):
    def test_duplicates_in_a_reply_are_saved_once(self):
        repeated = (GOOD_REPLY + "\nQ: What does a dynamic array do when its buffer is full?\n"
                    "A: It allocates a larger buffer.\n")
        result = self.generate([repeated])
        fronts = [card["front"] for card in result["cards"]]
        self.assertEqual(len(fronts), len(set(fronts)))
        self.assertEqual(result["metrics"]["rejected"].get("duplicate"), 1)

    def test_invalid_cards_are_dropped_and_valid_ones_saved(self):
        reply = GOOD_REPLY + ("\nQ: What is a heap? Why use it?\nA: A tree.\n"
                              "Q: How many children does a heap node have?\nA: Exactly 3 children.\n"
                              "Q: Who teaches the course?\nA: See https://example.com.\n")
        result = self.generate([reply])
        self.assertEqual(len(ScriptedLlm.prompts), 1)   # enough valid cards: no second call
        self.assertEqual(len(result["cards"]), 5)
        self.assertEqual(result["metrics"]["rejected"],
                         {"multiple_questions": 1, "unsupported_number": 1, "unsafe": 1})

    def test_the_count_is_a_target_with_a_small_tolerance(self):
        many = "\n".join(f"Q: Which element does step {letter} of extract-min in a binary heap move?\n"
                         f"A: Extract-min swaps the root with the last element, case {letter}."
                         for letter in "bcdefghjklmnopqr")   # not "a": a stopword, so its card would repeat another
        result = self.generate([many], target=4)
        self.assertEqual(len(result["cards"]), 4 + flashcard_service.EXTRA_CARDS_ALLOWED)
        self.assertGreater(result["metrics"]["rejected"]["over_limit"], 0)


if __name__ == "__main__":
    unittest.main()
