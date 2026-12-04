"""Document-based Summary generation: number of LLM calls, recovery of a failed call, nothing partial saved."""
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend import auth_store, indexed_document_store, summary_service, summary_store

REPEAT = RuntimeError("prediction aborted, token repeat limit reached (status code: -1)")
TAKEAWAYS = "\n# Key Takeaways\n- One point\n- Two point\n- Three point\n- Four point"


class Response:
    def __init__(self, content, done_reason="stop"):
        self.content, self.usage_metadata = content, {"input_tokens": 10, "output_tokens": 5}
        self.response_metadata = {"done_reason": done_reason}


class ScriptedLlm:
    """Replies from `script` by call number (an exception is raised); other calls get a complete reply."""
    script: dict = {}
    prompts: list = []
    clients: list = []
    temperatures: list = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        ScriptedLlm.clients.append(kwargs)

    def invoke(self, prompt):
        ScriptedLlm.prompts.append(prompt)
        ScriptedLlm.temperatures.append(self.kwargs["temperature"])
        number = len(ScriptedLlm.prompts)
        reply = ScriptedLlm.script.get(number)
        if isinstance(reply, Exception):
            raise reply
        if reply is not None:
            return reply
        if "STUDY NOTES:" in prompt:
            return Response("# Document Overview\nBig picture." + TAKEAWAYS)
        notes = f"## Subject {number}\nThe scheduler orders ready work, case {chr(64 + number)}."
        return Response(f"# Document Overview\nBig picture.\n{notes}{TAKEAWAYS}" if "# Document Overview" in prompt else notes)


def _text(size: int) -> str:
    lines = [f"Fact {index}: the scheduler orders ready work." for index in range(size // 40)]
    return "\n".join(lines)[:size]


class SummaryGenerationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        db = Path(self.temp.name) / "summary.db"
        for patcher in (patch.object(auth_store, "DATABASE_PATH", db), patch.object(indexed_document_store, "DATABASE_PATH", db),
                        patch.object(summary_store, "DATABASE_PATH", db),
                        patch.object(indexed_document_store, "INDEXED_FILES_PATH", Path(self.temp.name) / "missing.json")):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.owner = auth_store.create_user("Rec", "recovery@example.com", "long-password-r")["id"]
        # Many extracted topics: they must not influence the number of calls.
        indexed_document_store.upsert_indexed_document(self.owner, "doc.pdf", {
            "hash": "h", "chunks": 1, "path": "doc.pdf", "topic_schema_version": 8,
            "topics": [{"topic_id": f"topic_{n}", "name": f"Topic {n}"} for n in range(25)]})

    def run_summary(self, size, script=None, text=None):
        ScriptedLlm.script, ScriptedLlm.prompts, ScriptedLlm.clients, ScriptedLlm.temperatures = script or {}, [], [], []
        chunks = [{"content": text or _text(size), "metadata": {"page": 0, "start_index": 0}}]
        with patch.object(summary_service, "ChatOllama", ScriptedLlm), \
             patch.object(summary_service, "get_document_chunks", return_value=chunks), \
             patch.object(summary_service, "resolve_generation_model", return_value="runtime"):
            return summary_service.generate_document_summary(self.owner, "doc.pdf", model_id="m", regenerate=True)

    def cached(self):
        with patch.object(summary_service, "resolve_generation_model", return_value="runtime"):
            return summary_service.generate_document_summary(self.owner, "doc.pdf", model_id="m", cache_only=True)

    @staticmethod
    def document_text(prompt):
        return prompt.split("DOCUMENT TEXT:\n", 1)[1].rsplit("\nEND OF DOCUMENT TEXT", 1)[0]

    def test_short_document_is_one_plain_text_call(self):
        result = self.run_summary(20000)
        self.assertEqual((len(ScriptedLlm.prompts), result["metrics"]["llm_calls"], result["metrics"]["document_parts"]), (1, 1, 1))
        [client] = ScriptedLlm.clients
        self.assertNotIn("format", client)   # no JSON mode
        self.assertEqual((client["num_ctx"], client["num_predict"], client["temperature"]),
                         (summary_service.SUMMARY_NUM_CTX, summary_service.SUMMARY_OUTPUT_TOKENS, 0))

    def test_the_model_reads_repaired_words(self):
        result = self.run_summary(0, text="UNIX is an operating system. U NIX has pipes.\nThe coun ter is shared; the counter is wrong.")
        self.assertIn("UNIX has pipes.\nThe counter is shared", ScriptedLlm.prompts[0])
        self.assertEqual(result["metrics"]["broken_words_repaired"], 2)

    def test_long_document_uses_one_call_per_consecutive_part_plus_one(self):
        text = _text(60000)
        result = self.run_summary(0, text=text)
        self.assertEqual(result["metrics"]["llm_calls"], 4)   # 3 parts + overview, for 25 extracted topics
        parts = [self.document_text(prompt) for prompt in ScriptedLlm.prompts[:3]]
        self.assertEqual("".join("".join(parts).split()), "".join(text.split()))   # every line, once, in order
        self.assertEqual([item["topic_name"] for item in result["topic_summaries"]], ["Subject 1", "Subject 2", "Subject 3"])
        self.assertTrue(all(name in ScriptedLlm.prompts[3] for name in ("## Subject 1", "## Subject 2", "## Subject 3")))
        self.assertEqual(result["final_summary"], {"overview": "Big picture.",
                                                   "key_takeaways": ["One point", "Two point", "Three point", "Four point"]})

    def test_parts_learn_earlier_headings_and_repeats_are_resolved_without_extra_calls(self):
        chapter = "## Introduction to Economics\n"
        script = {1: Response(chapter + "Scarcity forces choices.\n## Trade\nTrade moves goods."),
                  2: Response(chapter + "Opportunity cost is the value of the best alternative.\n- Opportunity cost guides choices.\n## Markets\nPrices move."),
                  3: Response(chapter + "It also covers policy.\n- Taxes fund public goods.\n## Money\nMoney stores value.")}
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            result = self.run_summary(60000, script)
        self.assertEqual(result["metrics"]["llm_calls"], 4)   # still 3 parts + overview
        self.assertNotIn("Headings already used", ScriptedLlm.prompts[0])
        self.assertIn('earlier parts: "Introduction to Economics"; "Trade". Do not use them again', ScriptedLlm.prompts[1])
        self.assertIn('earlier parts: "Introduction to Economics"; "Trade"; ', ScriptedLlm.prompts[2])   # each once, title first
        self.assertIn('"Markets"', ScriptedLlm.prompts[2])
        self.assertIn("still cover all of this text", ScriptedLlm.prompts[2])
        self.assertEqual([item["topic_name"] for item in result["topic_summaries"]],
                         ["Introduction to Economics", "Trade", "Opportunity cost", "Markets", "Introduction to Economics", "Money"])
        self.assertEqual([item["topic_id"] for item in result["topic_summaries"]], [f"section_{n}" for n in range(1, 7)])
        self.assertEqual(result["topic_summaries"][4]["subsections"][0]["content"]["items"], ["Taxes fund public goods."])
        self.assertEqual((result["metrics"]["headings_renamed"], result["metrics"]["repeated_headings_kept"]), (1, 1))
        log = output.getvalue()
        self.assertIn("[summary] part=2/3 headings=['Introduction to Economics', 'Markets']", log)
        self.assertIn("[summary] merged headings=['Introduction to Economics', 'Trade', 'Opportunity cost', 'Markets'", log)
        self.assertIn("repeated_headings_kept=['Introduction to Economics']", log)
        for content in ("Taxes fund", "Scarcity forces", "the scheduler orders ready work"):
            self.assertNotIn(content, log)   # headings only: no notes, no document text

    def test_second_half_of_a_split_text_also_learns_the_first_halfs_headings(self):
        self.run_summary(10000, {1: REPEAT, 2: REPEAT})
        self.assertNotIn("Headings already used", ScriptedLlm.prompts[2])
        self.assertIn('earlier parts: "Subject 3"', ScriptedLlm.prompts[3])

    def test_repeat_limit_is_retried_with_other_sampling_for_that_part_only(self):
        result = self.run_summary(60000, {2: REPEAT})
        self.assertEqual((result["metrics"]["llm_calls"], result["metrics"]["llm_retries"]), (5, 1))
        self.assertEqual(ScriptedLlm.prompts[1], ScriptedLlm.prompts[2])
        self.assertEqual(ScriptedLlm.temperatures, [0, 0, 0.3, 0, 0])
        self.assertEqual({(client["model"], client["num_ctx"], client["num_predict"]) for client in ScriptedLlm.clients},
                         {("runtime", summary_service.SUMMARY_NUM_CTX, summary_service.SUMMARY_OUTPUT_TOKENS)})   # no model reload

    def test_text_that_fails_twice_is_summarized_in_two_halves(self):
        text = _text(10000)
        result = self.run_summary(0, {1: REPEAT, 2: Response("no headings at all")}, text=text)
        self.assertEqual((result["metrics"]["llm_calls"], result["metrics"]["split_parts"]), (5, 1))   # 2 failed, 2 halves, overview
        halves = [self.document_text(prompt) for prompt in ScriptedLlm.prompts[2:4]]
        self.assertEqual("".join("".join(halves).split()), "".join(text.split()))
        self.assertEqual(len(result["topic_summaries"]), 2)

    def test_reply_cut_off_at_the_output_limit_is_not_accepted_as_complete(self):
        cut = Response("# Document Overview\nBig picture.\n## First\nOnly the beginning", done_reason="length")
        result = self.run_summary(10000, {1: cut})
        self.assertEqual(result["metrics"]["llm_calls"], 4)   # no identical retry: straight to two halves + overview
        self.assertNotIn("First", [item["topic_name"] for item in result["topic_summaries"]])

    def test_reply_cut_off_inside_the_takeaways_keeps_the_finished_parts(self):
        cut = Response("# Document Overview\nBig picture.\n## Scheduling\nThe scheduler orders ready work."
                       "\n# Key Takeaways\n- One point\n- Two point\n- Three point\n- Fo", done_reason="length")
        result = self.run_summary(10000, {1: cut})
        self.assertEqual(result["metrics"]["llm_calls"], 1)
        self.assertEqual(result["final_summary"]["key_takeaways"], ["One point", "Two point", "Three point"])

    def test_heading_that_only_copies_the_layout_example_is_retried(self):
        result = self.run_summary(2000, {1: Response("# Document Overview\nBig.\n## Heading of the first main section\nText." + TAKEAWAYS)})
        self.assertEqual((result["metrics"]["llm_calls"], result["metrics"]["llm_retries"]), (2, 1))
        self.assertTrue(all(item["topic_name"] for item in result["topic_summaries"]))

    def test_missing_overview_or_takeaways_costs_one_short_call_not_a_new_summary(self):
        result = self.run_summary(5000, {1: Response("## Scheduling\nThe scheduler orders ready work.")})
        self.assertEqual(result["metrics"]["llm_calls"], 2)
        self.assertIn("STUDY NOTES:", ScriptedLlm.prompts[1])
        self.assertEqual([item["topic_name"] for item in result["topic_summaries"]], ["Scheduling"])

    def test_persistent_failure_is_bounded_and_keeps_the_saved_summary(self):
        saved = self.run_summary(10000)
        with self.assertRaisesRegex(ValueError, r"part=1/1 half=1/2\. Last error: .*token repeat limit"):
            self.run_summary(10000, {number: REPEAT for number in range(1, 50)})
        self.assertEqual(len(ScriptedLlm.prompts), 4)
        self.assertEqual(self.cached()["summary_id"], saved["summary_id"])

    def test_a_later_part_failing_saves_nothing(self):
        with self.assertRaises(ValueError):
            self.run_summary(60000, {number: REPEAT for number in range(3, 50)})
        self.assertEqual(self.cached()["status"], "not_generated")

    def test_unsupported_content_is_flagged_not_hidden(self):
        reply = Response("# Document Overview\nBig picture.\n## Scheduling\nThe scheduler orders ready work.\n"
                         "## Invented\nQuantum compilers entangle photons since 1987." + TAKEAWAYS)
        result = self.run_summary(5000, {1: reply})
        good, invented = result["topic_summaries"]
        self.assertEqual(good["grounding_warnings"], [])
        self.assertEqual(invented["grounding_warnings"], ["low_lexical_support_from_document", "numbers_not_in_document: 1987"])
        self.assertEqual(result["metrics"]["flagged_sections"], 1)


if __name__ == "__main__":
    unittest.main()
