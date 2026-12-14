"""Factual accuracy of generated summaries: statements the document clearly refutes are not saved, valid
paraphrases are, long notes are shortened only between statements, and formulas survive in tables. No LLM."""

import unittest

from backend import summary_accuracy, summary_service
from backend.summary_accuracy import NotesChecker, SourceIndex, missing_case, problem
from backend.summary_document import parse_notes
from test_summary_generation_recovery import Response, ScriptedLlm, SummaryGenerationTests as _Generation

TEXT = (
    "UDP does not guarantee delivery of packets. TCP guarantees delivery of packets in order. TCP retransmits lost segments after a timeout. "
    "If TCP does not receive an acknowledgement, it retransmits the segment. Paging increases memory utilization by removing external "
    "fragmentation. Increasing the quantum reduces context switches but worsens response time. Thrashing decreases CPU utilization. "
    "Multiprogramming increases CPU utilization. A single append costs O(n) in the worst case. Searching a balanced tree costs O(log n) time. "
    "Breadth-first search runs in O(V + E). Threads are faster to create than processes. The window must hold at least 4 segments. "
    "Pages are 4 KB in size. The disk block is 8 KB. A kilobyte is 210 bytes. The hit ratio is 0.95. The server listens on port 8080. "
    "FTP uses ports 20,21: control and data. Pi is 3.14159. The cluster served 1 000 requests. The client sends a request to the server. "
    "Not all systems support demand paging. LRU does not suffer from Belady's anomaly. FIFO may suffer from Belady's anomaly. "
    "Effective access time is EAT = h * t + (1 - h) * 2t. A process has three states: ready, running and blocked.")
INDEX = SourceIndex(TEXT)
TAKEAWAYS = "\n# Key Takeaways\n- Paging removes external fragmentation\n- The hit ratio is 0.95\n- TCP retransmits lost segments"


class StatementTests(unittest.TestCase):
    def test_statements_the_document_refutes_are_found(self):
        for reason, heading, statement in (
            ("contradicted", "", "UDP guarantees delivery of packets."),              # although TCP does guarantee it
            ("contradicted", "UDP", "Guarantees delivery of packets."),
            ("contradicted", "", "TCP does not guarantee delivery of packets."),
            ("contradicted", "", "LRU suffers from Belady's anomaly."),
            ("contradicted", "", "Paging decreases memory utilization."),
            ("contradicted", "", "Multiprogramming decreases CPU utilization."),
            ("contradicted", "", "The window must hold at most 4 segments."),
            ("contradicted", "", "The window must hold at least 7 segments."),
            ("contradicted", "", "Pages are 8 KB in size."),                           # 8 is elsewhere in the document
            ("unsupported_number", "", "The server listens on port 80."),
            ("unsupported_number", "", "It was introduced in 1987."),
            ("unsupported_formula", "", "Searching a balanced tree costs O(n log n) time."),
            ("unsupported_formula", "", "EAT = h * t - (1 - h) * 2t"),
        ):
            with self.subTest(statement=statement):
                self.assertEqual(problem(statement, INDEX, heading), reason)

    def test_valid_paraphrases_and_notations_are_kept(self):
        for heading, statement in (
            ("TCP", "Guarantees delivery of packets."), ("TCP and UDP", "TCP guarantees delivery."), ("", "UDP offers no delivery guarantee."),
            ("", "TCP receives an acknowledgement for each segment."),                # the text denies it only as a condition
            ("Multiprogramming", "Increases CPU utilization."), ("Thrashing", "Decreases CPU utilization."),
            ("", "The server receives a request from the client."), ("", "Processes are slower to create than threads."),
            ("", "Decreasing the quantum increases context switches."), ("Smaller quantum", "Increases context switches."),
            ("", "Some systems support demand paging."), ("", "FIFO suffers from Belady's anomaly in some cases."),
            ("", "BFS runs in O(E + V)."), ("", "The window needs 4 or more segments."), ("", "The hit ratio is 95%."),
            ("", "A kilobyte is 2^10 bytes."), ("", "Pi is approximately 3.14."), ("", "The cluster served 1,000 requests."),
            ("", "FTP uses ports 20 and 21."), ("", "A process has 3 states."), ("", "The 4 main ideas are paging, threads, windows and ports."),
            ("", "EAT = h*t + (1-h)*2t"), ("", "2. The client sends a request."),
            ("", "Reliable transport relies on retransmission."), ("", "UDP trades reliability for lower overhead."),   # new words
        ):
            with self.subTest(heading=heading, statement=statement):
                self.assertEqual(problem(statement, INDEX, heading), "")

    def test_a_cost_gets_the_case_the_text_states_it_for(self):
        self.assertEqual(missing_case("A single append costs O(n).", "", INDEX), "worst case")
        self.assertEqual(missing_case("A single append costs O(n).", "Worst-case analysis", INDEX), "")
        self.assertEqual(missing_case("Searching costs O(log n).", "", INDEX), "")
        self.assertEqual(NotesChecker(TEXT).text("A single append costs O(n)."), "A single append costs O(n) (worst case).")

    def test_only_the_wrong_sentence_and_what_depends_on_it_are_removed(self):
        checker = NotesChecker(TEXT)
        self.assertEqual(checker.text("TCP retransmits lost segments. UDP guarantees delivery of packets. It is therefore reliable. Pages are 4 KB."),
                         "TCP retransmits lost segments. Pages are 4 KB.")
        self.assertEqual(checker.metrics()["removed_reasons"], {"contradicted": 1, "depends_on_removed": 1})

    def test_a_reading_does_not_depend_on_the_length_of_the_document(self):
        """Every statement is compared only with the sentences sharing its words."""
        filler = " ".join(f"Subject number {number} explains filler{number} in detail." for number in range(13, 3000))
        checker = NotesChecker(f"{TEXT} {filler}")
        self.assertEqual(checker.text("UDP guarantees delivery of packets."), "")
        self.assertLess(len(checker.index.related({"udp", "guarante", "deliver"})), 10)


class OverviewNotesTests(unittest.TestCase):
    def shared(self, notes, limit):
        result = summary_service._shared_notes(notes, limit)
        self.assertLessEqual(len(result), limit)
        return result

    def test_notes_that_fit_are_unchanged(self):
        self.assertEqual(self.shared([("A", "Text.\n- x"), ("B", "More.")], 1000), "## A\nText.\n- x\n\n## B\nMore.")

    def test_long_notes_are_cut_only_between_statements_and_use_the_space(self):
        lines = [f"Fact {number} holds for every value, but only when the buffer is not full." for number in range(200)]
        paragraph = " ".join(lines[:60])
        notes = [("Long", "\n".join(lines)), ("Short", "One short fact."), ("Paragraph", paragraph)]
        result = self.shared(notes, 6000)
        self.assertGreater(len(result), 5800)                      # unused space of the short section is given to the others
        self.assertIn("## Short\nOne short fact.", result)
        for section in result.split("\n\n"):
            self.assertTrue(section.endswith((".", "fact.")), section[-60:])
            self.assertNotIn("not full. Fact 60 ", section)
        self.assertTrue(all(line in lines for line in result.split("\n\n")[0].split("\n")[1:]))

    def test_every_section_is_named_even_when_none_of_its_text_fits(self):
        result = self.shared([(f"Subject {number}", "word " * 500) for number in range(10)], 300)
        self.assertEqual(result.count("## Subject"), 10)


class TableTests(unittest.TestCase):
    def table(self, *lines):
        [section] = parse_notes("## Rules\n" + "\n".join(lines))["sections"]
        return section["groups"][0][1]

    def test_bars_of_formulas_stay_in_their_cell(self):
        [table] = self.table("| Rule | Formula | Note |", "|---|---|---|", "| Bayes | P(A|B) = P(B|A)P(A)/P(B) | posterior |",
                             "| Size | |V| + |E| | graph |", "| Or | `a|b` | bitwise |", "| Plain | x | y |")
        self.assertEqual(table["rows"], [["Bayes", "P(A|B) = P(B|A)P(A)/P(B)", "posterior"], ["Size", "|V| + |E|", "graph"],
                                         ["Or", "a|b", "bitwise"], ["Plain", "x", "y"]])

    def test_a_formula_in_the_header_does_not_add_a_column(self):
        [table] = self.table("| Event | P(A|B) |", "|---|---|", "| rain | 0.3 |")
        self.assertEqual((table["headers"], table["rows"]), (["Event", "P(A|B)"], [["rain", "0.3"]]))

    def test_ordinary_tables_and_prose_are_read_as_before(self):
        [table] = self.table("|a|b|c|", "|---|---|---|", "|1|2|3|", "|4|5|")
        self.assertEqual(table["rows"], [["1", "2", "3"], ["4", "5", ""]])
        self.assertEqual([block["type"] for block in self.table("|V| is the number of vertices.", "|E| is the number of edges.")],
                         ["paragraph", "paragraph"])


class SavedSummaryTests(_Generation):
    """Through generate_document_summary: what is saved and how many calls it costs."""

    def test_wrong_statements_are_saved_nowhere_and_cost_no_call(self):
        reply = Response("# Document Overview\nThe text covers transport. UDP guarantees delivery of packets.\n## Transport\n"
                         "TCP retransmits lost segments. UDP guarantees delivery of packets.\n- The server listens on port 80.\n- Pages are 4 KB in size.\n"
                         "## Wrong only\nPaging decreases memory utilization.\n# Key Takeaways\n- LRU suffers from Belady's anomaly\n"
                         "- The default port since 1987\n- The hit ratio is 0.95")
        result = self.run_summary(0, {1: reply}, text=TEXT)
        self.assertEqual([item["topic_name"] for item in result["topic_summaries"]], ["Transport"])
        [section] = result["topic_summaries"]
        self.assertEqual((section["overview"], section["subsections"][0]["content"]["items"]),
                         ("TCP retransmits lost segments.", ["Pages are 4 KB in size."]))
        self.assertEqual(result["final_summary"]["overview"], "The text covers transport.")
        # The two wrong takeaways are gone; one verified statement of the notes joins the remaining one.
        self.assertEqual(result["final_summary"]["key_takeaways"], ["The hit ratio is 0.95", "TCP retransmits lost segments."])
        metrics = result["metrics"]
        self.assertEqual((metrics["llm_calls"], metrics["sections_removed"]), (1, 1))
        self.assertEqual(metrics["removed_reasons"], {"contradicted": 4, "unsupported_number": 2})

    def test_a_wrong_overview_is_replaced_by_the_checked_headings(self):
        reply = Response("# Document Overview\nUDP guarantees delivery of packets.\n## Transport\nTCP retransmits lost segments.\n## Paging\nPages are 4 KB." + TAKEAWAYS)
        self.assertEqual(self.run_summary(0, {1: reply}, text=TEXT)["final_summary"]["overview"], "This document covers: Transport; Paging.")

    def test_a_wrong_statement_never_reaches_the_overview_call(self):
        wrong = Response("## Transport\nUDP guarantees delivery of packets. TCP retransmits lost segments.")
        result = self.run_summary(0, {1: wrong}, text=f"{TEXT}\n{'The scheduler orders ready work.' * 1200}")
        self.assertGreater(len(ScriptedLlm.prompts), 2)
        self.assertIn("TCP retransmits lost segments.", ScriptedLlm.prompts[-1])
        self.assertNotIn("UDP guarantees delivery", ScriptedLlm.prompts[-1])
        self.assertEqual(result["metrics"]["llm_calls"], len(ScriptedLlm.prompts))

    def test_notes_that_are_wrong_throughout_save_nothing_and_keep_the_previous_summary(self):
        good = self.run_summary(0, {1: Response("# Document Overview\nBig.\n## Paging\nPages are 4 KB." + TAKEAWAYS)}, text=TEXT)
        with self.assertRaisesRegex(ValueError, "agree with the document"):
            self.run_summary(0, {1: Response("# Document Overview\nBig.\n## Transport\nUDP guarantees delivery of packets." + TAKEAWAYS)}, text=TEXT)
        self.assertEqual(self.cached()["summary_id"], good["summary_id"])

    def test_a_section_unrelated_to_the_document_is_left_out(self):
        unrelated = "## Photonics\nCompilers entangle photons magically.\n- Superconducting qubits collapse wavefunctions\n- Lasers teleport electrons\n"
        reply = Response("# Document Overview\nBig.\n## Paging\nPages are 4 KB. Paging increases memory utilization by removing external fragmentation. "
                         "TCP retransmits lost segments after a timeout.\n## Transport\nThe client sends a request to the server. Threads are faster to create than processes.\n"
                         + unrelated + TAKEAWAYS)
        result = self.run_summary(0, {1: reply}, text=TEXT)
        self.assertEqual([item["topic_name"] for item in result["topic_summaries"]], ["Paging", "Transport"])

    def test_passages_the_notes_leave_out_are_measured(self):
        names = ["alpha", "bravo", "cedar", "delta", "ember", "fjord", "grove", "heron"]
        text = "\n".join(f"The {name} component stores {name} records and protects {name} tables. " * 30 for name in names)
        one = self.run_summary(0, {1: Response("# Document Overview\nBig.\n## Alpha\nThe alpha component stores records." + TAKEAWAYS.replace("0.95", "high"))}, text=text)
        every = self.run_summary(0, {1: Response("# Document Overview\nBig.\n" + "".join(f"## {name}\nThe {name} component stores {name} records.\n" for name in names)
                                                 + TAKEAWAYS.replace("0.95", "high"))}, text=text)
        self.assertGreaterEqual(one["metrics"]["passages_uncovered"], one["metrics"]["passages"] // 2)
        self.assertEqual(every["metrics"]["passages_uncovered"], 0)
        self.assertEqual(one["metrics"]["llm_calls"], 1)           # measured, never retried


# Only the new tests run here; the inherited ones already run in their own module.
for _name in [name for name in dir(_Generation) if name.startswith("test_")]:
    if _name not in SavedSummaryTests.__dict__:
        setattr(SavedSummaryTests, _name, None)
del _Generation


if __name__ == "__main__":
    unittest.main()
