"""Tests for backend/quiz_diagnostics.py and its wiring into the live Quiz pipeline.

These tests prove two things at once, matching the instrumentation brief:
1. The diagnostics module itself records timing/call/retry data correctly in
   isolation (no quiz pipeline involved).
2. Wiring it into quiz_service.py does not change
   Quiz generation behavior, output, or error handling -- only observes it.

No new tokenizer, no new database table, no change to prompts/models/retry
limits/validation rules is exercised or asserted here.
"""

import json
import tempfile
import time
import unittest
from contextlib import contextmanager, ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from quiz_fixtures import candidates, make_chunks, spread_facts

from backend import quiz_diagnostics, quiz_service, quiz_store


@contextmanager
def capture_diagnostics():
    """Spy on quiz_diagnostics.start_run so a test can inspect the QuizRunDiagnostics
    object a real generate_quiz() call created, after the call returns."""
    captured = []
    original_start_run = quiz_diagnostics.start_run

    @contextmanager
    def spy(*args, **kwargs):
        with original_start_run(*args, **kwargs) as diag:
            captured.append(diag)
            yield diag

    with patch.object(quiz_diagnostics, "start_run", spy):
        yield captured


class DiagnosticsUnitTests(unittest.TestCase):
    """The diagnostics module in isolation -- no quiz pipeline involved."""

    def test_summary_records_total_latency(self):
        diag = quiz_diagnostics.QuizRunDiagnostics(request_id="r1")
        time.sleep(0.001)
        summary = diag.summary()
        self.assertIn("total_ms", summary)
        self.assertGreaterEqual(summary["total_ms"], 0)

    def test_llm_call_counters_are_correct(self):
        diag = quiz_diagnostics.QuizRunDiagnostics(request_id="r2")
        diag.record_llm_call(stage="planner", model="m", elapsed_ms=10, success=True)
        diag.record_llm_call(stage="planner", model="m", elapsed_ms=10, success=True)
        diag.record_llm_call(stage="generator", model="m", elapsed_ms=10, success=True)
        diag.record_llm_call(stage="generator", model="m", elapsed_ms=10, success=True)
        diag.record_llm_call(stage="generator", model="m", elapsed_ms=10, success=True)
        diag.record_llm_call(stage="repair", model="m", elapsed_ms=10, success=True)
        summary = diag.summary()
        self.assertEqual(summary["llm_calls"], 6)
        self.assertEqual(summary["planner_calls"], 2)
        self.assertEqual(summary["generator_calls"], 3)
        self.assertEqual(summary["repair_calls"], 1)
        self.assertEqual(summary["validator_calls"], 0)

    def test_retries_are_counted_correctly(self):
        diag = quiz_diagnostics.QuizRunDiagnostics(request_id="r3")
        diag.record_retry(concept_id="S1", original_attempt=1, retry_attempt=1, reason="rejected", stage="validation")
        diag.record_retry(concept_id="S2", original_attempt=1, retry_attempt=1, reason="rejected", stage="validation")
        diag.record_retry(concept_id="S1", original_attempt=1, retry_attempt=2, reason="still rejected", stage="validation")
        summary = diag.summary()
        self.assertEqual(summary["retry_count"], 3)
        self.assertEqual(len(diag.retries), 3)

    def test_failed_llm_call_is_recorded_with_exception_type(self):
        diag = quiz_diagnostics.QuizRunDiagnostics(request_id="r4")
        record = diag.record_llm_call(
            stage="generator", model="m", elapsed_ms=5, success=False,
            exception_type="RuntimeError", reason="model unavailable",
        )
        self.assertFalse(record.success)
        self.assertEqual(record.exception_type, "RuntimeError")
        summary = diag.summary()
        self.assertEqual(summary["llm_calls"], 1)
        self.assertEqual(summary["generator_calls"], 1)

    def test_missing_token_metadata_records_null_not_a_fake_number(self):
        diag = quiz_diagnostics.QuizRunDiagnostics(request_id="r5")
        record = diag.record_llm_call(
            stage="planner", model="m", elapsed_ms=5, success=True,
            input_tokens=None, output_tokens=None,
        )
        self.assertIsNone(record.input_tokens)
        self.assertIsNone(record.output_tokens)
        # Must not raise, and must not invent a numeric token count anywhere in the summary.
        summary = diag.summary()
        self.assertNotIn("token_count", summary)

    def test_null_diagnostics_is_a_safe_noop_outside_a_run(self):
        diag = quiz_diagnostics.get_current()
        self.assertIsInstance(diag, quiz_diagnostics._NullDiagnostics)
        diag.record_llm_call(stage="planner", model="m", elapsed_ms=1, success=True)
        diag.record_retry(concept_id="S1", original_attempt=1, retry_attempt=1, reason="x", stage="validation")
        diag.record_context(stage="planner", num_chunks=1, total_chars=1, prompt=None)
        diag.absorb_pipeline_timings({"llm_calls": 1})
        self.assertEqual(diag.summary(), {})
        self.assertEqual(diag.log_summary(), {})

    def test_absorb_pipeline_timings_is_defensive_against_minimal_mocked_dicts(self):
        """Existing tests mock inner generation functions with minimal timings dicts
        (e.g. {"llm_calls": 1, "rejection_reasons_by_slot": {}}) -- absorb must not KeyError."""
        diag = quiz_diagnostics.QuizRunDiagnostics(request_id="r6")
        diag.absorb_pipeline_timings({"llm_calls": 1, "rejection_reasons_by_slot": {}})
        summary = diag.summary()
        self.assertEqual(summary["llm_calls"], 1)
        self.assertEqual(summary["retrieval_ms"], 0)
        self.assertEqual(summary["generation_ms"], 0)

    def test_context_var_is_isolated_between_runs(self):
        with quiz_diagnostics.start_run(request_id="outer") as outer_diag:
            self.assertIs(quiz_diagnostics.get_current(), outer_diag)
        # After the context exits, get_current() must fall back to the null recorder again.
        self.assertIsInstance(quiz_diagnostics.get_current(), quiz_diagnostics._NullDiagnostics)


class _FakeV3DiagModel:
    """Minimal ChatOllama stand-in for the live Study Units pipeline diagnostics tests."""
    payloads = []

    def __init__(self, **_kwargs):
        pass

    def stream(self, prompt):
        response = self.invoke(prompt)
        yield SimpleNamespace(content=response.content, response_metadata=getattr(response, "response_metadata", {}))

    def invoke(self, _prompt):
        return SimpleNamespace(content=json.dumps(self.__class__.payloads.pop(0)), response_metadata={})


def _v3_diag_chunks(count: int) -> list[dict]:
    return make_chunks(count, facts_per_chunk=2, prefix="chunk")


def _v3_diag_candidates(count: int) -> list[dict]:
    return candidates(spread_facts(count))


class GenerateQuizWrapperBehaviorTests(unittest.TestCase):
    """The public generate_quiz() entry point, through the real Study Units (no
    Planner) document-scope pipeline with only chunk retrieval and the LLM mocked out,
    proving the instrumentation wrapper changes nothing about the returned quiz."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.database_path = Path(self.temp_dir.name) / "diagnostics.db"
        self.database_patch = patch.object(quiz_store, "DATABASE_PATH", self.database_path)
        self.database_patch.start()

    def tearDown(self):
        self.database_patch.stop()
        self.temp_dir.cleanup()

    def _document(self, document_id: str) -> dict:
        return {"id": document_id, "title": "Doc", "hash": "hash"}

    @contextmanager
    def _mocked_pipeline(self, document, candidate_count: int = 12):
        # the single candidate call (Normal Quiz is single-choice only: no multiple_select call)
        _FakeV3DiagModel.payloads = [{"questions": _v3_diag_candidates(candidate_count)}]
        with ExitStack() as stack:
            stack.enter_context(patch.object(quiz_service, "_document_lookup", return_value={document["id"]: document}))
            stack.enter_context(patch.object(quiz_service, "get_document_chunks", return_value=_v3_diag_chunks(12)))
            stack.enter_context(patch.object(quiz_service, "ChatOllama", _FakeV3DiagModel))
            stack.enter_context(patch.object(quiz_service, "save_quiz_validation_event"))
            yield

    def test_wrapper_output_matches_calling_the_internal_function_directly(self):
        """Same mocked pipeline, two different document_ids (so caching can't hide a
        difference), called once through the public wrapper and once through the internal
        function it wraps -- content must be identical aside from run-unique ids/timestamps."""
        doc_a, doc_b = self._document("doc-a.pdf"), self._document("doc-b.pdf")

        with self._mocked_pipeline(doc_a):
            via_wrapper = quiz_service.generate_quiz(doc_a["id"], "easy", "document", question_count=12)

        with self._mocked_pipeline(doc_b):
            via_internal = quiz_service._generate_quiz(doc_b["id"], "easy", "document", question_count=12)

        def strip(quiz):
            return [
                {key: value for key, value in question.items() if key not in ("id",)}
                for question in quiz["questions"]
            ]

        self.assertEqual(strip(via_wrapper), strip(via_internal))
        self.assertEqual(via_wrapper["question_count"], via_internal["question_count"])
        self.assertEqual(
            via_wrapper["assessment_plan"]["type_distribution"],
            via_internal["assessment_plan"]["type_distribution"],
        )

    def test_wrapper_records_a_diagnostics_summary_with_expected_counts(self):
        document = self._document("doc-c.pdf")
        with capture_diagnostics() as captured, self._mocked_pipeline(document):
            result = quiz_service.generate_quiz(document["id"], "easy", "document", question_count=12)

        self.assertEqual(len(captured), 1)
        summary = captured[0].summary()
        self.assertEqual(result["question_count"], 12)
        self.assertGreaterEqual(summary["total_ms"], 0)
        self.assertEqual(summary["requested_questions"], 12)
        self.assertEqual(summary["generated_questions"], 12)
        self.assertEqual(summary["validated_questions"], 12)
        # One initial call already supplies all 12 valid candidates -- no repair/fill needed.
        self.assertEqual(summary["llm_calls"], 1)
        self.assertEqual(summary["cache_hit"], False)

    def test_cache_hit_path_still_logs_a_summary(self):
        document = self._document("doc-d.pdf")
        with self._mocked_pipeline(document):
            quiz_service.generate_quiz(document["id"], "easy", "document", question_count=12)

        with capture_diagnostics() as captured, self._mocked_pipeline(document):
            second = quiz_service.generate_quiz(document["id"], "easy", "document", question_count=12)

        summary = captured[0].summary()
        self.assertEqual(summary["cache_hit"], True)
        self.assertEqual(second["question_count"], 12)

    def test_failure_path_is_recorded_and_the_original_error_still_propagates(self):
        document = self._document("doc-e.pdf")
        # The Study Units pipeline only fails the whole request closed when the candidate pool is
        # completely empty (spec case E) -- a non-empty pool below question_count is persisted
        # as a partial quiz instead of raising. An empty initial response (and the single
        # bounded top-up after it) keeps the pool empty, so this still exercises the real
        # failure/diagnostics path.
        _FakeV3DiagModel.payloads = [{"questions": []}]

        with capture_diagnostics() as captured, \
             patch.object(quiz_service, "_document_lookup", return_value={document["id"]: document}), \
             patch.object(quiz_service, "get_document_chunks", return_value=_v3_diag_chunks(12)), \
             patch.object(quiz_service, "ChatOllama", _FakeV3DiagModel), \
             patch.object(quiz_service, "save_quiz_validation_event"):
            with self.assertRaises(quiz_service.QuizGenerationError):
                quiz_service.generate_quiz(document["id"], "easy", "document", question_count=12)

        self.assertEqual(len(captured), 1)
        summary = captured[0].summary()
        self.assertIn("failure", summary)
        self.assertEqual(summary["failure"]["exception_type"], "QuizGenerationError")
        # One initial call plus the single bounded top-up: the hard ceiling of the live pipeline.
        self.assertEqual(summary["llm_calls"], 2)


if __name__ == "__main__":
    unittest.main()
