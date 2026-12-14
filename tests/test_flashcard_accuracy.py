"""Factual accuracy of generated flashcards: a saved card agrees with the text, is complete and makes sense on
its own, near-duplicates are saved once, and the cards cover the whole text. No LLM."""

import unittest

from backend import flashcard_service
from flashcard_fixtures import GOOD_REPLY, GOOD_REPLY_CARDS, FlashcardStoreTestCase, ScriptedLlm, page_chunks

TEXT = (
    "UDP does not guarantee delivery of packets. TCP guarantees reliable delivery because it retransmits lost segments. "
    "HTTP listens on port 8080 in this example. Paging increases memory utilization by removing external fragmentation. "
    "A single append costs O(n) in the worst case. Searching a balanced tree costs O(log n) time. "
    "The kinetic energy is E = m * v^2 / 2 for a body. The cache hit ratio reaches 0.95 in the benchmark. "
    "A process has three states: ready, running and blocked. A kilobyte is 210 bytes. The window must hold at least 4 segments. "
    "A mutex is a lock that protects shared data. Quick sort is faster than merge sort in practice. "
    "Threads share the address space of their process.")


def problem(front, back, text=TEXT, language="auto"):
    return flashcard_service.card_problem(front, back, text, flashcard_service._words(text), language)


class CardAccuracyTests(unittest.TestCase):
    def check(self, expected, cards):
        for front, back in cards:
            with self.subTest(front=front, back=back):
                self.assertEqual(problem(front, back), expected)

    def test_a_fact_the_text_denies_or_reverses_is_rejected(self):
        self.check("contradicted", (
            ("What does UDP provide for packets?", "UDP guarantees delivery of packets."),
            ("What does TCP do for delivery?", "TCP does not guarantee reliable delivery."),
            ("What does paging do to memory utilization?", "Paging decreases memory utilization by removing external fragmentation."),
            ("How many segments must the window hold?", "At most 4 segments."),
        ))

    def test_numbers_formulas_and_terms_must_be_in_the_text(self):
        self.check("unsupported_number", (("Which port does HTTP listen on?", "80"), ("Which port does HTTP listen on?", "Port 808."),
                                          ("What hit ratio does the cache reach?", "90%")))
        self.check("unsupported_formula", (("How much does searching a balanced tree cost?", "O(n log n)"),
                                           ("What is the formula of kinetic energy?", "E = m + v^2 / 2")))
        self.check("ungrounded", (("Which protocol retransmits lost segments?", "SCTP"),))

    def test_a_cost_keeps_the_case_the_text_states_it_for(self):
        self.check("missing_condition", (("What is the cost of append?", "A single append costs O(n)."),))
        self.check("", (("What is the worst-case cost of append?", "O(n)"), ("What is the cost of append?", "O(n) in the worst case.")))

    def test_incomplete_answers_are_rejected(self):
        states = "What are the states of a process?"
        self.check("incomplete", (
            (states, "The states of a process are:"), (states, "Ready, running and"), ("What is a mutex?", "A lock that protects shared data (from"),
            ("What is a mutex?", "The document does not specify what a mutex is."), ("What is a mutex?", "See the figure above."),
            ("Is quick sort faster than merge sort in practice?", "Yes."),
        ))

    def test_questions_must_name_their_subject(self):
        answer = "Threads share the address space of their process."
        self.check("vague", tuple((front, answer) for front in (
            "How does it work?", "Why is this algorithm faster?", "What are they used for?", "What is the main advantage of this approach?")))
        self.check("", tuple((front, answer) for front in (
            "Why is it important to share an address space?", "How do threads use the memory of their process?",
            "How is a list stored when it is full?", "What does AND do?")))

    def test_valid_technical_cards_are_kept(self):
        self.check("", (
            ("What hit ratio does the cache reach?", "95%"), ("How many states does a process have?", "3"),
            ("How many bytes is a kilobyte?", "2^10 bytes"), ("What is the formula of kinetic energy?", "E = mv^2/2"),
            ("Which sort is faster in practice, quick sort or merge sort?", "Quick sort"),
            ("What does UDP not guarantee?", "Delivery of packets."), ("Why is UDP unreliable?", "It does not guarantee delivery of packets."),
            ("What does TCP guarantee?", "TCP guarantees reliable delivery."), ("How much does searching a balanced tree cost?", "O(log n)"),
            ("How many segments must the window hold?", "At least 4 segments."), ("What is a mutex?", "A lock that protects shared data."),
        ))

    def test_a_correct_answer_is_grounded_in_text_whose_spaces_were_lost(self):
        glued = "Embeddedsystemsaretightlycoupledtotheirenvironmentandhaverealtimeconstraints."
        self.assertEqual(problem("How do embedded systems relate to their environment?", "They are tightly coupled to their environment.", glued), "")
        self.assertEqual(problem("How do embedded systems relate to their environment?", "Kernels schedule virtual machines fairly.", glued), "ungrounded")


class EnglishLectureTests(unittest.TestCase):
    """Paraphrases, formulas, units, abbreviations and code of an English lecture, as a model words them."""
    TEXT = (
        "Virtual memory lets a process run even when only part of its address space is resident in main memory. A page fault occurs when "
        "the referenced page is not in memory; the OS then loads it from disk. The Translation Lookaside Buffer (TLB) caches recent page "
        "table entries. Pages are 4 KB in size. Effective access time is EAT = h * t + (1 - h) * 2t, where h is the hit ratio. "
        "LRU does not suffer from Belady's anomaly. Shortest Job First minimises average waiting time. "
        "Hash table lookup takes O(1) on average and O(n) in the worst case. Building a heap takes \u0398(n) time. Binary search runs in "
        "O(log2 n). Matrix multiplication costs O(n\u00b3). The recurrence is T(n) = 2T(n/2) + n. Bayes' rule is P(A|B) = P(B|A) P(A) / P(B). "
        "Throughput rose from 1,200 to 2,400 requests per second. The F1 score was 0.873. UDP is connectionless and does not retransmit "
        "lost datagrams. In Go, := declares and initialises a variable. A larger quantum reduces context switches but worsens response time. "
        "At most 5 readers may enter at once.")

    def test_valid_cards_are_kept(self):
        for front, back in (
            ("What is virtual memory?", "A technique that allows a process to execute with only part of its address space loaded in main memory."),
            ("What happens after a page fault?", "The operating system loads the missing page from disk."),
            ("What does TLB stand for?", "Translation Lookaside Buffer"), ("How large is a page?", "4KB"),
            ("What is the formula for effective access time?", "EAT = h*t + (1-h)*2t, where h is the hit ratio."),
            ("Does LRU suffer from Belady's anomaly?", "No, LRU does not suffer from it."),
            ("What is the average cost of a hash table lookup?", "O(1)"), ("What does building a heap cost?", "O(n) time."),
            ("What does binary search cost?", "O(log n)"), ("What does matrix multiplication cost?", "O(n^3)"),
            ("What is the recurrence given for divide and conquer?", "T(n) = 2T(n/2) + n"), ("State Bayes' rule.", "P(A|B) = [P(B|A) * P(A)] / P(B)"),
            ("How did throughput change?", "It doubled from 1200 to 2400 requests per second."), ("What was the F1 score?", "87.3%"),
            ("Why is UDP unreliable?", "Lost datagrams are never retransmitted."), ("What does := do in Go?", "It declares and initializes a variable."),
            ("What does a smaller quantum do?", "It increases context switches but improves response time."),
            ("How many readers may enter at once?", "Up to 5 readers."),
        ):
            with self.subTest(front=front, back=back):
                self.assertEqual(problem(front, back, self.TEXT), "")

    def test_a_question_about_the_other_direction_may_have_the_opposite_answer(self):
        text = "Increasing the quantum reduces context switches but worsens response time."
        self.assertEqual(problem("What does a smaller quantum do?", "It increases context switches but improves response time.", text), "")

    def test_a_negation_in_another_clause_does_not_hide_a_contradiction(self):
        text = "Shortest Job First minimises average waiting time but it cannot be implemented exactly."
        self.assertEqual(problem("What does SJF do to average waiting time?", "It maximizes average waiting time.", text), "contradicted")

    def test_wrong_cards_are_rejected(self):
        for reason, front, back in (
            ("contradicted", "What does LRU suffer from?", "LRU suffers from Belady's anomaly."),
            ("contradicted", "What does UDP do with lost datagrams?", "UDP retransmits lost datagrams."),
            ("contradicted", "What does SJF do to average waiting time?", "It maximizes average waiting time."),
            ("contradicted", "What does a larger quantum do?", "A larger quantum increases context switches."),
            ("contradicted", "How many readers may enter at once?", "At least 5 readers."),
            ("unsupported_number", "How large is a page?", "8 KB"), ("unsupported_formula", "What does binary search cost?", "O(n^2)"),
            ("unsupported_formula", "What is the formula for EAT?", "EAT = h * t - (1 - h) * 2t"),
            ("missing_condition", "What does a hash table lookup cost?", "O(n)"),
        ):
            with self.subTest(front=front, back=back):
                self.assertEqual(problem(front, back, self.TEXT), reason)


class NearDuplicateTests(unittest.TestCase):
    def duplicate(self, first, second):
        kept, card = ({"front": front, "back": back} for front, back in (first, second))
        return flashcard_service.is_duplicate(card, [kept])

    def test_the_same_question_reworded_with_the_same_answer_is_a_duplicate(self):
        mutex = ("What is a mutex?", "A lock that protects shared data.")
        self.assertTrue(self.duplicate(mutex, ("Define a mutex.", "A lock that protects shared data from concurrent access.")))
        self.assertTrue(self.duplicate(mutex, ("What is the purpose of a mutex?", "It is a lock that protects shared data.")))
        self.assertFalse(self.duplicate(mutex, ("What is a mutex used with?", "Condition variables and waiting queues.")))

    def test_symbols_and_direction_keep_cards_apart(self):
        for first, second in (
            (("What is C?", "A compiled language."), ("What is C++?", "C with classes.")),
            (("What does x + 1 return?", "The next item."), ("What does x - 1 return?", "The previous item.")),
            (("What converts text to binary?", "The encoder."), ("What converts binary to text?", "The decoder.")),
            (("What is the worst-case cost of append?", "O(n) copies of the buffer."), ("What is the average cost of append?", "O(1) copies of the buffer.")),
        ):
            with self.subTest(second=second[0]):
                self.assertFalse(self.duplicate(first, second))


class GenerationTests(FlashcardStoreTestCase):
    def test_a_reply_with_too_many_cards_keeps_the_end_of_the_document(self):
        names = ["amber", "birch", "cedar", "delta", "ember", "fjord", "grove", "heron", "islet", "jetty"]
        text = " ".join(f"The {name} module stores {name} records and cleans {name} tables during {name} maintenance." for name in names)
        crowded = [("amber", verb) for verb in ("stores", "cleans", "maintenance", "module", "records", "tables")]
        reply = "\n".join([f"Q: What about {verb} in the {name} module?\nA: The {name} module stores {name} records, {verb}." for name, verb in crowded]
                          + [f"Q: What does the {name} module store?\nA: The {name} module stores {name} records." for name in names[6:]])
        result = self.generate([reply], chunk_source=page_chunks([("c1", text)]), target=4)
        fronts = " ".join(card["front"] for card in result["cards"])
        self.assertEqual((len(result["cards"]), result["metrics"]["rejected"]["over_limit"]), (6, 4))
        for name in names[6:]:
            self.assertIn(name, fronts)

    def test_wrong_cards_are_dropped_without_another_call(self):
        wrong = ("\nQ: What does insert cost in a binary heap?\nA: Insert costs O(n log n).\n"
                 "Q: How does it work?\nA: Insert places the element at the end.\n"
                 "Q: What does the buffer do when append finds it full?\nA: Append allocates:\n")
        result = self.generate([GOOD_REPLY + wrong])
        self.assertEqual((len(result["cards"]), len(ScriptedLlm.prompts)), (GOOD_REPLY_CARDS, 1))
        self.assertEqual(result["metrics"]["rejected"], {"unsupported_formula": 1, "vague": 1, "incomplete": 1})


if __name__ == "__main__":
    unittest.main()
