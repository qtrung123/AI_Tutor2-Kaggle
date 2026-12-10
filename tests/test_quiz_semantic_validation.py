import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from backend import quiz_store
from backend.quiz_validation import validate_question_semantics


CHUNK = {
    "content": "TCP uses acknowledgements to support reliable delivery.",
    "metadata": {"chunk_id": "hash_1", "source": "lecture.pdf", "page": 0},
}
RAW_QUESTION = {
    "questions": [{
        "question": "How do acknowledgements contribute to the TCP behavior described here?",
        "options": [
            "A. They support reliable delivery",
            "B. They make delivery intentionally unreliable",
            "C. They replace transport delivery with connection naming",
            "D. They prevent delivery confirmation from being used",
        ],
        "correct_answer": "A",
        "explanation": "The cited material connects acknowledgements with reliable delivery.",
    }]
}


class FakeJudge:
    verdict = {}

    def __init__(self, **_kwargs):
        pass

    def invoke(self, _prompt):
        return SimpleNamespace(content=json.dumps(self.verdict))


class QuizSemanticValidationTests(unittest.TestCase):
    def test_accepted_semantic_verdict(self):
        FakeJudge.verdict = {
            "question_supported": True,
            "correct_answer_supported": True,
            "explanation_supported": True,
            "meaningful_concept": True,
            "distractor_quality": True,
            "difficulty_match": True,
            "detected_difficulty": "easy",
            "evidence_chunk_ids": ["hash_1"],
            "reasons": [],
        }
        verdict = validate_question_semantics(
            RAW_QUESTION["questions"][0], [CHUNK], "easy", "TCP", llm_factory=FakeJudge
        )
        self.assertTrue(verdict.hard_passed)
        self.assertTrue(verdict.quality_passed)

    def test_validator_evidence_ids_are_backend_owned(self):
        FakeJudge.verdict = {
            "question_supported": True,
            "correct_answer_supported": True,
            "explanation_supported": True,
            "meaningful_concept": True,
            "distractor_quality": True,
            "difficulty_match": True,
            "evidence_chunk_ids": ["not_cited_9"],
            "reasons": [],
        }
        verdict = validate_question_semantics(
            RAW_QUESTION["questions"][0], [CHUNK], "easy", "TCP", llm_factory=FakeJudge
        )
        self.assertEqual(verdict.evidence_chunk_ids, ["hash_1"])
        self.assertTrue(verdict.hard_passed)

    def test_validation_log_persists_research_metadata(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(
            quiz_store, "DATABASE_PATH", Path(directory) / "quiz.db"
        ):
            quiz_store.save_quiz_validation_event({
                "generation_run_id": "run-1", "document_id": "lecture.pdf",
                "document_hash": "doc-hash", "topic_id": "document",
                "difficulty": "easy", "batch_index": 1,
                "generation_attempt": 1, "candidate_index": 0,
                "generator_model": "generator", "generation_prompt_version": "topic_mcq_v1",
                "validator_model": "judge", "validator_prompt_version": "semantic_grounding_v1",
                "candidate_question": RAW_QUESTION["questions"][0], "cited_chunk_ids": ["hash_1"],
                "evidence_chunk_ids": ["hash_1"], "hard_passed": True, "quality_passed": True,
                "accepted": True, "outcome": "accepted", "verdict": {"question_supported": True},
                "rejection_reasons": [], "latency_ms": 4,
            })
            rows = quiz_store.list_quiz_validation_events("run-1")
        self.assertEqual(rows[0]["generator_model"], "generator")
        self.assertNotIn("topic_schema_version", rows[0])
        self.assertEqual(json.loads(rows[0]["evidence_chunk_ids_json"]), ["hash_1"])


if __name__ == "__main__":
    unittest.main()
