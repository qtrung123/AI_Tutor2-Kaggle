"""Regression: Summary v6 topic notes when a call aborts (Ollama "token repeat limit reached").

A raised error loses every topic of the batch call. Retries must change the sampling, shrink the
request to one topic, and finally drop the derived-subsection contract for that topic, without losing
evidence or accepting an incomplete summary.
"""
import json
import unittest

from backend import summary_service
from tests.test_summary_derived_sections import EVIDENCE, TOPICS

REPEAT = RuntimeError("prediction aborted, token repeat limit reached (status code: -1)")


class FakeResponse:
    def __init__(self, content):
        self.content, self.usage_metadata, self.response_metadata = content, {}, {}


def _reply(topic_ids, sections=None):
    return json.dumps({"topics": [{"topic_id": topic_id,
                                   "overview": "Round robin and shortest job first schedule ready processes.",
                                   "subsections": sections or []} for topic_id in topic_ids]})


def _topic_ids(prompt):
    return [line.split(":", 1)[1].strip() for line in prompt.splitlines() if line.startswith("TOPIC_ID:")]


class Recorder:
    """make_llm factory: records each attempt's options and every prompt; `answer(prompt)` replies."""

    def __init__(self, answer):
        self.answer, self.options, self.prompts = answer, [], []

    def __call__(self, options):
        self.options.append(options)
        recorder = self

        class _Llm:
            def invoke(self, prompt):
                recorder.prompts.append(prompt)
                reply = recorder.answer(prompt)
                if isinstance(reply, Exception):
                    raise reply
                return FakeResponse(reply)
        return _Llm()


class DerivedTopicRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.evidence = [(topic, EVIDENCE[topic["topic_id"]]) for topic in TOPICS]
        self.assertEqual(summary_service._derive_flags(self.evidence), [False, True, False])

    def run_generation(self, answer):
        recorder = Recorder(answer)
        result = summary_service._generate_topic_summaries(recorder, "notes.pdf", TOPICS, self.evidence)
        return result, recorder

    def test_derived_topic_that_keeps_aborting_gets_a_plain_note_on_the_last_attempt(self):
        def answer(prompt):
            ids = _topic_ids(prompt)
            if "topic_sched" in ids and summary_service.DERIVE_SECTIONS_MARKER in prompt:
                return REPEAT   # every request that asks this topic for derived subsections aborts
            return _reply(ids)

        (summaries, metrics), recorder = self.run_generation(answer)
        self.assertEqual([item["topic_id"] for item in summaries], ["topic_paging", "topic_sched", "topic_terms"])
        self.assertEqual(metrics["plain_fallback_topics"], ["topic_sched"])
        self.assertEqual([_topic_ids(prompt) for prompt in recorder.prompts], [
            ["topic_paging", "topic_sched", "topic_terms"], ["topic_paging", "topic_sched", "topic_terms"],
            ["topic_paging"], ["topic_sched"], ["topic_terms"], ["topic_sched"]])
        last = recorder.prompts[-1]
        self.assertNotIn(summary_service.DERIVE_SECTIONS_MARKER, last)
        self.assertIn("REQUIRED_SUBTOPICS_IN_ORDER: []", last)
        # Same evidence as the derived request: nothing is dropped from the topic.
        self.assertIn(EVIDENCE["topic_sched"][0]["content"].strip()[:summary_service.MAX_CHARS_PER_CHUNK], last)
        self.assertEqual(len(recorder.options), summary_service.SUMMARY_TOPIC_ATTEMPTS)

    def test_plain_attempt_ignores_derived_headings(self):
        def answer(prompt):
            ids = _topic_ids(prompt)
            if summary_service.DERIVE_SECTIONS_MARKER in prompt:
                return REPEAT
            # A stray derived heading in the plain reply has no required subtopic to bind to.
            return _reply(ids, [{"heading": "Round Robin", "content_type": "paragraph",
                                 "paragraph": "Each ready process gets a fixed time quantum in turn."}])

        (summaries, _metrics), _recorder = self.run_generation(answer)
        self.assertEqual(summaries[1]["subsections"], [])

    def test_derived_topic_recovered_alone_keeps_its_derived_sections(self):
        sections = [
            {"heading": "Round Robin", "content_type": "paragraph",
             "paragraph": "Each ready process gets a fixed time quantum in turn and returns to the tail of the queue."},
            {"heading": "Shortest Job First", "content_type": "paragraph",
             "paragraph": "The process with the smallest estimated burst runs first, minimizing average waiting time."},
        ]

        def answer(prompt):
            ids = _topic_ids(prompt)
            if len(ids) > 1:
                return REPEAT
            return _reply(ids, sections if ids == ["topic_sched"] else None)

        (summaries, metrics), recorder = self.run_generation(answer)
        self.assertEqual([section["subtopic_name"] for section in summaries[1]["subsections"]],
                         ["Round Robin", "Shortest Job First"])
        self.assertEqual(metrics["plain_fallback_topics"], [])
        self.assertIn(summary_service.DERIVE_SECTIONS_MARKER, recorder.prompts[3])   # topic_sched alone, still derived

    def test_success_on_the_first_call_is_unchanged(self):
        (summaries, metrics), recorder = self.run_generation(lambda prompt: _reply(_topic_ids(prompt)))
        self.assertEqual(len(summaries), 3)
        self.assertEqual((metrics["topic_calls"], metrics["topic_retries"]), (1, 0))
        self.assertEqual(recorder.options, [{}])

    def test_invalid_reply_on_every_attempt_raises_instead_of_saving_a_partial_summary(self):
        with self.assertRaisesRegex(ValueError, r"3 of 3 topics after 4 attempts"):
            self.run_generation(lambda _prompt: "not json")


if __name__ == "__main__":
    unittest.main()
