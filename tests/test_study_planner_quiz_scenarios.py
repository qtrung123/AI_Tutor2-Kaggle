"""Simplified personalized study planning: the two quiz scenarios end to end (API + database).

1. Plan BEFORE the quiz: Summary + Flashcards -> Quiz -> Review. A completed quiz then
   - >= 60%: keeps the schedule exactly as it is;
   - <  60%: suggests only the missing Review / Quiz Retry (30 minutes each, Review first),
             reusing a review already planned after the quiz. Nothing is written until confirmed,
             and the Study Queue offers the same suggestions.
2. Quiz BEFORE the plan, from the latest completed score:
   - none:   Summary + Flashcards -> Quiz -> Review;
   - < 60%:  Review -> Flashcards -> Quiz Retry;
   - >= 60%: Review -> Flashcards (no Quiz Retry).

Learner-local now: Thu 2026-09-24 12:00 (UTC offset 0), available every day 18:00-21:00.
"""

import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from planner_fixtures import PlannerDatabaseMixin
from backend import study_planner_store
from backend.main import app

NOW = "2026-09-24T12:00:00"
QUIZ_AT = "2026-09-24T10:00:00+00:00"


def activities(session):
    """"summary+flashcards" for a combined session, else the activity itself."""
    return "+".join(step["activity_type"] for step in session["steps"]) or session["activity_type"]


class QuizScenarioTests(PlannerDatabaseMixin, unittest.TestCase):
    def setUp(self):
        self.start_planner_database()
        self.alice = self.user("Alice")
        self.add_document(self.alice, "mkt", "Marketing")
        self.client = TestClient(app)
        response = self.client.post("/api/auth/login", json={"email": "alice-planner@example.com",
                                                             "password": "long-password-x"})
        self.assertEqual(response.status_code, 200, response.text)
        for day in range(7):
            self.client.post("/api/planner/availability", json={"start_at": "18:00", "end_at": "21:00",
                                                                "is_recurring": True, "day_of_week": day})
        self.plan = self.client.post("/api/planner/plans", json={"title": "Exams"}).json()
        self.base = f"/api/planner/plans/{self.plan['plan_id']}"
        self.client.post(f"{self.base}/materials", json={"document_id": "mkt"})

    # -- helpers -----------------------------------------------------------------------------------

    def at(self, stamp):
        """Rows written inside this block are created at `stamp` (UTC)."""
        return patch.object(study_planner_store, "utc_now_iso", return_value=stamp)

    def take_quiz(self, score):
        self.quiz_id = f"q{score}"
        self.add_quiz(self.alice, "mkt", f"q{score}")
        self.add_attempt(self.alice, "mkt", f"q{score}", score=score, answered=10, completed=True, completed_at=QUIZ_AT)

    def preview(self):
        response = self.client.post(f"{self.base}/preview", json={"utc_offset_minutes": 0, "local_now": NOW})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def confirm(self):
        response = self.client.post(f"{self.base}/confirm", json={"utc_offset_minutes": 0, "local_now": NOW})
        self.assertEqual(response.status_code, 201, response.text)

    def after_quiz(self, confirm=False):
        response = self.client.post(f"{self.base}/adaptation/apply", json={
            "trigger": {"kind": "quiz_completed", "document_id": "mkt", "quiz_id": self.quiz_id}, "utc_offset_minutes": 0,
            "local_now": NOW, "confirm": confirm})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def queue(self):
        response = self.client.get(f"{self.base}/candidates", params={"utc_offset_minutes": 0, "local_now": NOW})
        self.assertEqual(response.status_code, 200, response.text)
        return [item["activity_type"] for item in response.json()]

    def rows(self):
        return {s["session_id"]: s for s in study_planner_store.list_sessions(self.alice, plan_id=self.plan["plan_id"])}

    def plan_before_the_quiz(self):
        with self.at("2026-09-24T09:00:00+00:00"):   # confirmed an hour before the quiz
            self.assertEqual([activities(s) for s in self.preview()["sessions"]],
                             ["summary+flashcards", "quiz", "review"])
            self.confirm()
        return self.rows()

    # -- 1. plan before the quiz -------------------------------------------------------------------

    def test_plan_before_quiz_low_score_adds_only_the_missing_retry_after_confirmation(self):
        before = self.plan_before_the_quiz()
        self.take_quiz(4)   # 40%
        proposal = self.after_quiz()
        # The planned Review (after the quiz) is reused: only the Quiz Retry is suggested, after it.
        self.assertEqual((proposal["applied"], proposal["requires_confirmation"]), (False, True))
        self.assertEqual([(a["activity_type"], a["duration_minutes"]) for a in proposal["added"]], [("quiz_retry", 30)])
        review = next(s for s in before.values() if s["activity_type"] == "review")
        self.assertGreaterEqual(proposal["added"][0]["scheduled_start"], review["scheduled_end"])
        self.assertEqual((proposal["moved"], proposal["cancelled"]), ([], []))
        self.assertEqual(self.rows(), before)                # Preview -> Confirm: nothing written yet
        self.assertEqual(self.queue(), ["quiz_retry"])       # the Study Queue suggests the same

        applied = self.after_quiz(confirm=True)
        self.assertTrue(applied["applied"])
        rows = self.rows()
        for session_id, row in before.items():
            self.assertEqual(rows[session_id], row)          # every existing session untouched
        self.assertEqual(sorted(s["activity_type"] for s in rows.values() if s["session_id"] not in before),
                         ["quiz_retry"])
        # Asking again adds no duplicate, and the queue has nothing left to offer.
        self.assertEqual(self.after_quiz(confirm=True)["change_count"], 0)
        self.assertEqual(self.queue(), [])

    def test_plan_before_quiz_low_score_adds_review_and_retry_when_no_review_is_left(self):
        before = self.plan_before_the_quiz()
        review = next(s for s in before.values() if s["activity_type"] == "review")
        self.client.post(f"/api/planner/sessions/{review['session_id']}/skip", json={})
        self.take_quiz(3)   # 30%
        proposal = self.after_quiz()
        self.assertEqual([(a["activity_type"], a["duration_minutes"]) for a in proposal["added"]],
                         [("review", 30), ("quiz_retry", 30)])
        self.assertLessEqual(proposal["added"][0]["scheduled_end"], proposal["added"][1]["scheduled_start"])
        self.assertEqual(self.queue(), ["review", "quiz_retry"])

    def test_plan_before_quiz_passing_score_keeps_the_schedule_unchanged(self):
        before = self.plan_before_the_quiz()
        self.take_quiz(6)   # exactly 60%
        result = self.after_quiz(confirm=True)
        self.assertEqual((result["applied"], result["change_count"]), (False, 0))
        self.assertEqual(self.rows(), before)
        self.assertEqual(self.queue(), [])

    # -- 2. quiz before the plan -------------------------------------------------------------------

    def plan_after_the_quiz(self):
        with self.at("2026-09-24T11:00:00+00:00"):
            return [activities(s) for s in self.preview()["sessions"]], self.preview()

    def test_quiz_before_plan_low_score(self):
        self.add_flashcards(self.alice, "mkt", 10)
        self.take_quiz(4)
        kinds, body = self.plan_after_the_quiz()
        self.assertEqual(kinds, ["review", "flashcards", "quiz_retry"])
        self.assertEqual(body["sessions"][-1]["duration_minutes"], 30)
        self.assertNotIn("final_review", [s["reason"]["code"] for s in body["sessions"]])
        self.assertEqual(self.rows(), {})                     # preview only
        with self.at("2026-09-24T11:00:00+00:00"):
            self.confirm()
        self.assertEqual(self.queue(), [])                    # the plan was built from the score: nothing extra

    def test_quiz_before_plan_passing_score_has_no_retry(self):
        self.add_flashcards(self.alice, "mkt", 10)
        self.take_quiz(8)
        kinds, _ = self.plan_after_the_quiz()
        self.assertEqual(kinds, ["review", "flashcards"])

    def test_quiz_before_plan_without_a_score(self):
        kinds, _ = self.plan_after_the_quiz()
        self.assertEqual(kinds, ["summary+flashcards", "quiz", "review"])


if __name__ == "__main__":
    unittest.main()
