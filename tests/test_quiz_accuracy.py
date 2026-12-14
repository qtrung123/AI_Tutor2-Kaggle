"""Factual accuracy of generated quizzes: the answer key agrees with the evidence, exactly one option
is right, option texts survive storage, and explanations never argue for something else. No LLM."""

import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend import flashcard_quiz_service, quiz_service, quiz_store, quiz_units
from backend.quiz_units import CandidateRejected, build_study_units, validate_candidate
from quiz_fixtures import FakeModel, candidates, flashcard, make_chunks, raw_candidate

SCOPE = {"topic_id": "document", "name": "Entire document"}
TEXTS = (
    "The server listens on port 8080 for new connections. The buffer holds 32 bytes of data.",
    "UDP does not guarantee delivery of packets. A process can be in the ready, running or blocked state.",
    "Threads share memory with each other. Threads are created faster than processes. The scheduler uses TCP for transport.",
    "Paging increases memory utilization. There are three process states. Searching costs O(log n) time.",
)
PORT_QUOTE = "The server listens on port 8080 for new connections"


def units():
    return build_study_units([
        {"content": f"{text} {f'{word} background notes ' * 25}", "metadata": {"chunk_id": f"c{index}"}}
        for index, (text, word) in enumerate(zip(TEXTS, ("amber", "birch", "cedar", "dusty")))])


def check(question, correct, wrong, quote, explanation, bank=("Nothing of interest", "Remove every file", "Delete old pages")):
    raw = {"question": question, "options": [correct, *wrong], "answer_index": 0, "evidence_quote": quote, "explanation": explanation}
    return validate_candidate(raw, units(), [], "easy", 1, SCOPE, 1, language="english", distractor_bank=list(bank))


class AnswerKeyAgreesWithTheEvidenceTests(unittest.TestCase):
    def assert_contradicted(self, *args):
        with self.assertRaises(CandidateRejected) as caught:
            check(*args)
        self.assertEqual(caught.exception.code, "answer_contradicted")

    def test_a_key_on_a_wrong_option_is_rejected_when_the_quote_states_another_option(self):
        self.assert_contradicted("Which port does the server listen on?", "9090", ["8080", "7070", "6060"], PORT_QUOTE,
                                 "The server listens on port 8080.")
        self.assert_contradicted("Which protocol does the scheduler use?", "UDP", ["TCP", "ICMP", "ARP"],
                                 "The scheduler uses TCP for transport", "It uses TCP for transport.")
        self.assert_contradicted("How much data does the buffer hold?", "64 bytes", ["32 bytes", "16 bytes", "8 bytes"],
                                 "The buffer holds 32 bytes of data", "The buffer holds 64 bytes.")
        self.assert_contradicted("What does paging do to memory utilization?", "Decreases memory utilization",
                                 ["Increases memory utilization", "Removes pages", "Adds disks"],
                                 "Paging increases memory utilization", "Paging decreases memory utilization.")

    def test_an_answer_the_quote_denies_is_rejected(self):
        self.assert_contradicted("What does UDP do for packets?", "Guarantee delivery of packets",
                                 ["Encrypt payloads", "Compress payloads", "Order segments"],
                                 "UDP does not guarantee delivery of packets", "UDP guarantees delivery.")

    def test_correct_and_reworded_answers_are_still_accepted(self):
        for args in (
            ("Which port does the server listen on?", "8080", ["9090", "7070", "6060"], PORT_QUOTE, "The server listens on port 8080."),
            ("How many process states are there?", "3", ["4", "5", "6"], "There are three process states", "There are three states."),
            ("How much time does searching cost?", "O(log n)", ["O(n log n)", "O(n)", "O(1)"], "Searching costs O(log n) time",
             "Searching costs O(log n) time."),
            # what something lacks: the denied fact IS the answer
            ("What does UDP not provide for packets?", "Guarantee delivery", ["Open ports", "Route frames", "Send bytes"],
             "UDP does not guarantee delivery of packets", "UDP does not guarantee delivery."),
            # a paraphrase next to a distractor named in the same sentence
            ("How do threads compare with processes?", "Faster creation than processes", ["Processes", "They need disks", "They block"],
             "Threads are created faster than processes", "Creation is faster than for processes."),
        ):
            with self.subTest(args[1]):
                question, warnings = check(*args)
                self.assertEqual(question["options"][0], f"A. {args[1]}")
                self.assertNotIn("options_repaired", warnings)

    def test_a_number_or_acronym_found_nowhere_in_the_text_is_not_a_stated_answer(self):
        for answer, stated in (("8080", True), ("808", False), ("4040", False), ("3", True), ("32 bytes", True), ("48 bytes", False),
                               ("TCP", True), ("ICMP", False), ("O(log n)", True), ("shared memory", True)):
            self.assertEqual(quiz_units.answer_is_stated(answer, units()), stated, answer)


    def test_the_same_value_in_another_notation_is_stated(self):
        for answer, text, stated in (
            ("95%", "The hit ratio reaches 0.95", True), ("0.95", "The hit ratio reaches 95 percent", True), ("95%", "The hit ratio is 0.9", False),
            ("0.50", "The rate is 0.5", True), ("0.5", "The rate is .5", True), ("1,500,000", "It took 1.5 million steps", True),
            ("1,600,000", "It took 1.5 million steps", False), ("2^10", "A kilobyte is 2\u00b9\u2070 bytes", True), ("2^10", "A kilobyte is 210 bytes", True),
            ("2^10", "A kilobyte is 2^20 bytes", False), ("O(n^2)", "It costs O(n\u00b2) time", True), ("20", "There are twenty nodes", True),
            ("1.2.3.4", "The host is 1.2.3.5", False), ("F = m \u00d7 a", "Newton states F = m * a", True),
        ):
            with self.subTest(answer=answer, text=text):
                self.assertEqual(quiz_units.answer_is_stated(answer, [{"evidence_excerpt": text}]), stated)

    def test_a_count_of_listed_items_and_an_abbreviation_are_stated_by_the_quote(self):
        listed, spelled = "A process has these states: ready, running, blocked", "The central processing unit runs programs"
        for answer, stem, quote, stated in (
            ("3", "How many states can a process have?", listed, True), ("4", "How many states can a process have?", listed, False),
            ("3", "Which state comes first?", listed, False), ("CPU", "What runs programs?", spelled, True), ("GPU", "What runs programs?", spelled, False),
        ):
            with self.subTest(answer=answer, stem=stem):
                self.assertEqual(quiz_units.answer_is_stated(answer, [{"evidence_excerpt": quote}], stem, quote), stated)


class ExactlyOneCorrectOptionTests(unittest.TestCase):
    def test_a_quote_cut_inside_a_list_does_not_hide_another_correct_option(self):
        question, warnings = check("In which state can a process be?", "Ready", ["Running", "Deleted", "Archived"],
                                   "A process can be in the ready", "A process can be ready.")
        self.assertIn("options_repaired", warnings)
        self.assertNotIn("Running", " ".join(question["options"]))

    def test_a_true_statement_is_not_a_distractor_of_a_which_is_true_question(self):
        question, _ = check("Which statement about threads is true?", "They share memory with each other",
                            ["They are created faster than processes", "They encrypt disks", "They remove interrupts"],
                            "Threads share memory with each other", "Threads share memory.")
        self.assertNotIn("created faster", " ".join(question["options"]))

    def test_a_replacement_distractor_never_restates_the_quote(self):
        raw = raw_candidate(0, options=["reserves the shared resources", "reserves shared resources", "orders tasks", "maps names"])
        question, _ = validate_candidate(raw, build_study_units(make_chunks(12, 2)), [], "easy", 1, SCOPE, 1,
                                         distractor_bank=["reserves resources", "guards counters"])
        self.assertEqual(question["options"][1], "B. guards counters")

    def test_options_that_differ_in_a_number_symbol_or_negation_are_different(self):
        for first, second in (("Layer 3", "Layer 4"), ("O(log n)", "O(n log n)"), ("The data is ordered", "The data is not ordered")):
            self.assertFalse(quiz_units._options_alike(first, second), (first, second))
        self.assertTrue(quiz_units._options_alike("The scheduler", "A scheduler"))

    def test_formulas_are_compared_with_their_operators_and_order(self):
        for first, second in (("O(2^n)", "O(n^2)"), ("O(n!)", "O(n)"), ("P(A|B)", "P(B|A)"), ("P(A) * P(B)", "P(A) + P(B)"), ("x + 1", "x - 1"),
                              ("-5 degrees", "5 degrees"), ("a / b", "b / a"), ("Returns n + 1 items", "Returns n - 1 items")):
            self.assertFalse(quiz_units._options_alike(first, second), (first, second))
        for first, second in (("x + 1", "x+1"), ("O(n^2)", "O(n\u00b2)"), ("P(A) * P(B)", "P(A)P(B)"), ("A 32-bit word", "The 32 bit word"),
                              ("The TCP/IP model", "TCP/IP model"), ("Client-server model", "A client server model")):
            self.assertTrue(quiz_units._options_alike(first, second), (first, second))


class ExplanationTests(unittest.TestCase):
    def explain(self, explanation):
        question, warnings = check("Which port does the server listen on?", "8080", ["9090", "7070", "6060"], PORT_QUOTE, explanation)
        return question["explanation"], "explanation_replaced" in warnings

    def test_a_misleading_explanation_is_replaced_by_the_source_sentence(self):
        for explanation in (
            "Option B is correct because it is the default.",              # letters belong to the backend
            "The server always uses port 9090 here.",                      # argues for a wrong option
            "The server listens on port 8080, reserved in 1994.",          # a number the text never gives
            "Port 8080 resembles alternative webserver administrator dashboards everywhere.",   # outside knowledge
            "",
        ):
            with self.subTest(explanation):
                text, replaced = self.explain(explanation)
                self.assertTrue(replaced)
                self.assertEqual(text, "From the document: The server listens on port 8080 for new connections.")

    def test_a_consistent_explanation_is_kept(self):
        self.assertEqual(self.explain("The server listens on port 8080, not 9090."), ("The server listens on port 8080, not 9090.", False))


def card(number, front, back, sources=()):
    return {"flashcard_id": f"f{number}", "set_id": "s", "front": front, "back": back, "source_chunk_ids": list(sources)}


class FlashcardQuestionTests(unittest.TestCase):
    def test_option_texts_survive_storage_and_match_the_generated_response(self):
        """"A process ..." / "C is ..." lost their first word, and the generated response had no letters
        although the Quiz Player reads an option's first character as its letter."""
        backs = ["A mutex guards one critical section", "C is a compiled language", "B-tree nodes hold sorted keys", "Deadlock stops every process"]
        cards = [card(index, f"Prompt {name}?", back) for index, (name, back) in enumerate(zip(("alpha", "bravo", "gamma", "delta"), backs))]
        choice = flashcard_quiz_service._choice_question(cards[0], 1, flashcard_quiz_service.card_choice(cards[0], cards, random.Random(1)))
        matching = flashcard_quiz_service._matching_question(cards, 2, random.Random(1))
        with tempfile.TemporaryDirectory() as folder, patch.object(quiz_store, "DATABASE_PATH", Path(folder) / "quiz.db"):
            saved = quiz_store.save_quiz("doc.pdf", "easy", {"topic_id": "document", "questions": [choice, matching]}, "owner")
            stored = quiz_store.get_quiz_by_id(saved["quiz_id"], "owner")
        for created, question in zip(saved["questions"], stored["questions"]):
            self.assertEqual(created["options"], question["options"])
            self.assertEqual([option[:3] for option in question["options"]], ["A. ", "B. ", "C. ", "D. "])
            self.assertEqual(sorted(option[3:] for option in question["options"]), sorted(backs))
        self.assertEqual(stored["questions"][0]["options"]["ABCD".index(choice["correct_answer"])][3:], backs[0])

    def test_another_card_that_also_answers_the_question_is_not_a_distractor(self):
        cards = [card(0, "What is a mutex?", "A lock that protects shared data"),
                 card(1, "Define mutual exclusion lock.", "The lock that protects shared data."),
                 card(2, "Why use a mutex?", "It prevents race conditions"),
                 card(3, "What is paging?", "Fixed-size blocks of memory"), card(4, "What is a socket?", "An endpoint for communication"),
                 card(5, "What is a router?", "A device forwarding packets")]
        built = flashcard_quiz_service.card_choice(cards[0], cards, random.Random(1))
        self.assertEqual(set(built["options"]), {cards[index]["back"] for index in (0, 3, 4, 5)})
        self.assertIsNone(flashcard_quiz_service.card_choice(cards[0], cards[:5], random.Random(1)))

    def test_matching_never_holds_the_same_answer_twice_in_other_words(self):
        cards = [card(0, "Alpha?", "A lock that protects shared data"), card(1, "Bravo?", "The lock that protects shared data."),
                 card(2, "Gamma?", "Fixed-size blocks"), card(3, "Delta?", "An endpoint")]
        for group in flashcard_quiz_service.matching_groups(cards):
            self.assertFalse({"f0", "f1"} <= {item["flashcard_id"] for item in group})

    def test_items_of_one_list_are_never_blanked_together(self):
        texts = ["scheduler interrupts kernel scheduler interrupts"]
        vocabulary = flashcard_quiz_service.keyword_vocabulary(texts)
        for back, listed in (
            ("All running threads share their descriptors and registers during normal execution.", {"descriptors", "registers"}),
            ("Every process owns separate descriptors, registers and counters while it runs.", {"descriptors", "registers", "counters"}),
        ):
            built = flashcard_quiz_service.build_multi_blank(card(0, "Explain it?", back), vocabulary, random.Random(1))
            self.assertIsNotNone(built)
            self.assertLessEqual(len(listed & {blank["answer"] for blank in built["blanks"]}), 1, built["question"])

    def test_cards_of_a_replaced_file_version_are_left_out(self):
        chunks = [{"content": "x", "metadata": {"chunk_id": "new_0"}}]
        cards = [card(0, "a", "b", ["old_3"]), card(1, "a", "b", ["new_7"]), card(2, "a", "b", ["new_visual_9"]), card(3, "a", "b")]
        kept = flashcard_quiz_service.current_document_cards(cards, chunks)
        self.assertEqual([item["flashcard_id"] for item in kept], ["f1", "f2", "f3"])


class PipelineTests(unittest.TestCase):
    def generate(self, payloads, cards=(), count=12):
        FakeModel.reset(payloads)
        document = {"id": "lecture.pdf", "title": "lecture.pdf", "hash": "h"}
        with (patch.object(quiz_service, "ChatOllama", FakeModel), patch.object(quiz_service, "save_quiz_validation_event"),
              patch.object(quiz_service, "usable_flashcards", return_value=list(cards)),
              patch.object(quiz_service, "save_quiz", side_effect=lambda _d, _x, quiz, _o: quiz)):
            return quiz_service._generate_quiz_from_units(
                document=document, chunks=make_chunks(12, 2), difficulty="easy", owner_id="owner", model_id="qwen-test",
                regenerate=False, question_count=count)

    def test_wrong_keys_are_absorbed_by_the_surplus_without_another_call(self):
        wrong_key = {**raw_candidate(0), "answer_index": 1}   # its quote and explanation state option 0
        unstated = raw_candidate(1, question="How many queues does the scheduler keep?", options=["977", "978", "979", "980"])
        result = self.generate([{"questions": [wrong_key, unstated] + candidates(range(2, 14))}])
        plan = result["assessment_plan"]
        self.assertEqual((len(result["questions"]), plan["llm_calls"]), (12, 1))
        codes = plan["validation_results"]["rejection_codes"]
        self.assertEqual(codes, {"answer_contradicted": 1, "answer_not_in_context": 1})

    def test_a_model_question_asking_what_a_card_asks_is_dropped(self):
        mix = {"avoid_answers": set(), "avoid_sentences": set(), "card_pairs": [("What does the mutex do?", "It reserves resources")]}
        repeats = lambda stem, answer: quiz_service._repeats_mixed_question(   # noqa: E731
            {"question": stem, "_meta": {"answer_text": answer, "quote": ""}}, mix)
        self.assertTrue(repeats("What is the job of the mutex?", "Reserves resources"))
        self.assertFalse(repeats("What does the allocator do?", "Reserves resources"))
        self.assertFalse(repeats("What does the mutex do?", "Orders processes"))

    def test_every_key_of_a_mixed_quiz_points_at_the_fact_it_was_built_from(self):
        cards = [flashcard(fact, "question", source_chunk_ids=[f"chunk_{fact // 2 + 1}"]) for fact in range(14, 24)]
        result = self.generate([{"questions": candidates(range(14))}] * 3, cards)
        backs = {item["front"]: item["back"] for item in cards}
        facts = {raw_candidate(fact)["question"]: raw_candidate(fact) for fact in range(14)}
        checked = 0
        for question in result["questions"]:
            if question["question_type"] == "matching":
                prompts = [line.split(". ", 1)[1] for line in question["question"].split("\n")[1:]]
                for prompt, letter in zip(prompts, question["correct_answers"]):
                    self.assertEqual(question["options"]["ABCD".index(letter)][3:], backs[prompt])
                    checked += 1
            elif question["question_type"] == "single_choice":
                marked = question["options"]["ABCD".index(question["correct_answer"])][3:]
                raw = facts.get(question["question"])
                self.assertEqual(marked, raw["options"][raw["answer_index"]] if raw else backs[question["question"]])
                checked += 1
        self.assertGreater(checked, 5)


if __name__ == "__main__":
    unittest.main()
