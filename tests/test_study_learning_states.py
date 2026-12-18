"""Study Planner adaptive learning from quiz progress (Task 4).

Learning states, from persisted data only:
- no quiz yet               -> learn first (summary, flashcards), create a first quiz, then review;
- quiz created, not taken   -> study what is not studied yet, the initial quiz, then review;
- quiz < 60%                -> review, flashcards, quiz retry;
- quiz >= 60%               -> review, flashcards (no retry, no further score tiers).
Missing resources become explicit preparation steps; adaptation proposals are balanced like the initial plan. "Now" is Mon 2026-09-28 08:00
(scheduler) / Thu 2026-09-24 12:00 (adaptation engine).
"""

import unittest
from collections import Counter
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from unittest.mock import patch

from fastapi.testclient import TestClient
from planner_fixtures import PlannerDatabaseMixin
from test_study_scheduler import (
    MONDAY, ScheduleAssertions, context, day_of, make_state, material, weekly,
)

from backend import study_plan_api_service, study_planner_store
from backend.document_study_state import QuizState, derive_learning_state
from backend.main import app
from backend.study_adaptation import AdaptationContext, AdaptationTrigger, propose_adaptation
from backend.study_scheduler import plan_schedule, select_candidates

EVENINGS = weekly(*((d, "19:00", "21:00") for d in range(7)))
ADAPT_EVENINGS = weekly(*((d, "18:00", "21:00") for d in range(7)))


def with_quiz_created(state, quiz_id="q-new", questions=10):
    """A document whose quiz exists but was never attempted (no answers)."""
    quiz = QuizState(quiz_count=1, latest_quiz_id=quiz_id, latest_quiz_status="not_started",
                     latest_quiz_question_count=questions)
    learning_state, reason = derive_learning_state(state.summary, state.flashcards, quiz, 0, None)
    return replace(state, quiz=quiz, learning_state=learning_state, state_reason=reason)


def candidates(state, deadline=None):
    return select_candidates(material(state, deadline), MONDAY)


def plan(state):
    return [(c.activity_type, c.reason.code, c.estimated_minutes) for c in candidates(state)]


class LearningStateTests(ScheduleAssertions, unittest.TestCase):
    # -- no quiz created ---------------------------------------------------------------------------

    def test_no_quiz_learns_first_and_never_assumes_a_quiz_exists(self):
        new = candidates(make_state("d"))
        self.assertEqual([(c.activity_type, c.reason.metadata.get("preparation")) for c in new],
                         [("summary", "generate_summary"), ("flashcards", "create_flashcards"), ("quiz", "create_quiz"),
                          ("review", None)])
        quiz = new[2]
        self.assertIsNone(quiz.artifact_id)
        self.assertIn("create a first quiz in the Quiz tab", quiz.reason.message)
        self.assertEqual({c.reason.metadata["learning_stage"] for c in new}, {"no_quiz"})
        # Summary and flashcards already there: read and practice them (nothing to generate), then a
        # first quiz to create from those flashcards, then a review.
        ready = candidates(make_state("d", summary=True, cards=12))
        self.assertEqual([(c.activity_type, c.reason.metadata.get("preparation")) for c in ready],
                         [("summary", None), ("flashcards", None), ("quiz", "create_quiz"), ("review", None)])
        self.assertIn("read the summary", ready[0].reason.message)
        self.assertIn("practice the flashcards", ready[1].reason.message)

    def test_no_quiz_schedules_learning_before_the_quiz(self):
        ctx = context([material(make_state("d"), "2026-10-09")], EVENINGS)
        result = plan_schedule(ctx)
        self.assert_well_formed(result, ctx)
        kinds = [p.activity_type for p in result.proposals]
        self.assertEqual(kinds[:3], ["summary", "flashcards", "quiz"])
        self.assertLess(day_of(result.proposals[1].scheduled_start), day_of(result.proposals[2].scheduled_start))

    # -- quiz created, not attempted ----------------------------------------------------------------

    def test_quiz_created_but_not_attempted_gets_the_initial_quiz(self):
        state = with_quiz_created(make_state("d", summary=True))
        self.assertEqual(state.state_reason.code, "study_started")
        first = candidates(state)
        # Before: one lone 35-minute quiz. Now the summary is read first and a review follows.
        self.assertEqual([(c.activity_type, c.artifact_id, c.estimated_minutes) for c in first],
                         [("summary", None, 45), ("quiz", "q-new", 35), ("review", None, 30)])
        self.assertEqual({c.reason.metadata["learning_stage"] for c in first}, {"quiz_not_attempted"})
        self.assertIn("take the quiz you created", first[1].reason.message)
        # The existing quiz needs no new flashcards; once the summary was read, the quiz comes first.
        read = replace(state, completed_activities=("summary",))
        self.assertEqual([(c.activity_type, c.artifact_id) for c in candidates(read)], [("quiz", "q-new"), ("review", None)])
        # Without a summary it is generated first; the quiz follows on a later day.
        no_summary = candidates(with_quiz_created(make_state("d")))
        self.assertEqual([(c.activity_type, c.artifact_id) for c in no_summary],
                         [("summary", None), ("quiz", "q-new"), ("review", None)])
        ctx = context([material(with_quiz_created(make_state("d")))], EVENINGS)
        result = plan_schedule(ctx)
        self.assert_well_formed(result, ctx)
        self.assertLess(day_of(result.proposals[0].scheduled_start), day_of(result.proposals[1].scheduled_start))

    # -- scored quizzes ------------------------------------------------------------------------------

    def test_low_score_prioritizes_review_and_retry(self):
        steps = candidates(make_state("d", cards=20, percentage=40.0))
        self.assertEqual([(c.activity_type, c.reason.code, c.estimated_minutes) for c in steps],
                         [("review", "low_quiz_score", 30), ("flashcards", "retrieval_practice", 20),
                          ("quiz_retry", "low_quiz_score", 30)])
        self.assertIn("review the questions you missed", steps[0].reason.message)
        self.assertEqual(steps[0].reason.metadata["percentage"], 40.0)
        self.assertEqual(steps[-1].artifact_id, "q-d")

    def test_every_score_below_60_follows_the_same_sequence(self):
        # No separate "very low" tier any more: 0% and 59.9% get the same three steps.
        for percentage in (0.0, 17.0, 39.9, 40.0, 59.9):
            with self.subTest(percentage=percentage):
                steps = candidates(make_state("d", summary=True, cards=10, percentage=percentage))
                self.assertEqual([c.activity_type for c in steps], ["review", "flashcards", "quiz_retry"])
                self.assertEqual({c.reason.metadata["learning_stage"] for c in steps}, {"low_score"})

    def test_low_score_schedules_review_first_and_the_retry_on_a_later_day(self):
        ctx = context([material(make_state("d", summary=True, cards=10, percentage=17.0), "2026-10-09")], EVENINGS)
        result = plan_schedule(ctx)
        self.assert_well_formed(result, ctx)
        self.assertEqual(result.capacity.status, "on_track")
        self.assertEqual([p.activity_type for p in result.proposals], ["review", "flashcards", "quiz_retry"])
        days = [day_of(p.scheduled_start) for p in result.proposals]
        self.assertEqual(days[0], MONDAY.date())
        self.assertGreater(days[2], days[1])
        self.assertTrue(all(day < date(2026, 10, 9) for day in days))
        # No final review is added after a scored plan.
        self.assertNotIn("final_review", [p.reason.code for p in result.proposals])

    def test_every_learning_state_has_its_own_sequence(self):
        sequences = {
            "new": (make_state("d"), ["summary", "flashcards", "quiz", "review"]),
            "summary, no quiz": (make_state("d", summary=True), ["summary", "flashcards", "quiz", "review"]),
            "summary + cards, no quiz": (make_state("d", summary=True, cards=10), ["summary", "flashcards", "quiz", "review"]),
            "summary + cards studied": (replace(make_state("d", summary=True, cards=10),
                                                completed_activities=("flashcards", "summary")), ["quiz", "review"]),
            "quiz created": (with_quiz_created(make_state("d", summary=True)), ["summary", "quiz", "review"]),
            "17%": (make_state("d", summary=True, cards=10, percentage=17.0), ["review", "flashcards", "quiz_retry"]),
            "45%": (make_state("d", cards=10, percentage=45.0), ["review", "flashcards", "quiz_retry"]),
            "70%": (make_state("d", cards=10, percentage=70.0), ["review", "flashcards"]),
            "90%": (make_state("d", percentage=90.0), ["review", "flashcards"]),
        }
        for name, (state, expected) in sequences.items():
            with self.subTest(state=name):
                self.assertEqual([c.activity_type for c in candidates(state)], expected)

    def test_passing_score_reviews_then_practices_without_a_retry(self):
        for percentage in (60.0, 70.0, 90.0):
            with self.subTest(percentage=percentage):
                steps = candidates(make_state("d", cards=20, percentage=percentage))
                self.assertEqual([(c.activity_type, c.reason.code, c.estimated_minutes) for c in steps],
                                 [("review", "review_due", 30), ("flashcards", "retrieval_practice", 20)])
                self.assertEqual(steps[0].reason.metadata["learning_stage"], "passed_score")
        ctx = context([material(make_state("d", cards=20, percentage=90.0))], EVENINGS)
        result = plan_schedule(ctx)
        self.assert_well_formed(result, ctx)
        self.assertEqual(day_of(result.proposals[0].scheduled_start), MONDAY.date())   # no spaced-interval wait

    def test_score_threshold_is_60_only(self):
        for percentage, stage in ((59.9, "low_score"), (60.0, "passed_score"), (79.9, "passed_score"),
                                  (80.0, "passed_score")):
            with self.subTest(percentage=percentage):
                first = candidates(make_state("d", percentage=percentage))[0]
                self.assertEqual(first.reason.metadata["learning_stage"], stage)

    def test_score_steps_carry_no_topic_data(self):
        for percentage in (17.0, 40.0, 70.0):
            with self.subTest(percentage=percentage):
                for step in candidates(make_state("d", percentage=percentage)):
                    self.assertNotIn("weak_topics", step.reason.metadata)
                    self.assertNotIn("(", step.reason.message.split(":", 1)[-1])   # no topic list quoted

    # -- missing resources ---------------------------------------------------------------------------

    def test_never_asks_for_resources_that_do_not_exist(self):
        for state in (make_state("d", percentage=40.0), make_state("d", percentage=70.0), make_state("d", percentage=95.0)):
            with self.subTest(percentage=state.quiz.latest_completed.percentage):
                cards = [c for c in candidates(state) if c.activity_type == "flashcards"]
                # No set to practice: the flashcards step is an explicit "create flashcards" step.
                self.assertEqual([c.reason.metadata.get("preparation") for c in cards], ["create_flashcards"])
        with_cards = candidates(make_state("d", cards=10, percentage=40.0))
        self.assertEqual([c.reason.metadata.get("preparation") for c in with_cards if c.activity_type == "flashcards"],
                         [None])                         # recall practice with the existing set
        self.assertNotIn("written_quiz", [c.activity_type for c in with_cards])

    # -- multiple documents and deadlines ------------------------------------------------------------

    def test_multiple_documents_each_follow_their_own_state(self):
        materials = [material(make_state("new")), material(with_quiz_created(make_state("taken", summary=True))),
                     material(make_state("low", cards=10, percentage=45.0)), material(make_state("mid", percentage=65.0)),
                     material(make_state("top", percentage=92.0))]
        ctx = context(materials, EVENINGS)
        result = plan_schedule(ctx)
        self.assert_well_formed(result, ctx)
        first = {}
        for p in result.proposals:
            first.setdefault(p.document_id, (p.activity_type, p.reason.metadata.get("learning_stage")))
        self.assertEqual(first, {"new": ("summary", "no_quiz"), "taken": ("summary", "quiz_not_attempted"),
                                 "low": ("review", "low_score"), "mid": ("review", "passed_score"),
                                 "top": ("review", "passed_score")})
        self.assertEqual(max(Counter((p.document_id, p.scheduled_start[:10]) for p in result.proposals).values()), 1)
        self.assertEqual(plan_schedule(ctx), result)   # deterministic

    def test_low_score_before_a_close_deadline(self):
        ctx = context([material(make_state("d", cards=10, percentage=40.0), "2026-10-02")], EVENINGS)
        result = plan_schedule(ctx)
        self.assert_well_formed(result, ctx)
        self.assertEqual(result.capacity.status, "on_track")
        self.assertEqual([p.activity_type for p in result.proposals][:3], ["review", "flashcards", "quiz_retry"])
        for p in result.proposals:
            self.assertLess(day_of(p.scheduled_start), date(2026, 10, 2))
        # No time at all before the deadline: reported, never forced.
        tight = context([material(make_state("d", cards=10, percentage=40.0), "2026-09-29")], weekly((0, "19:00", "19:30")))
        short = plan_schedule(tight)
        self.assertEqual(short.capacity.status, "at_risk")
        self.assertIn("quiz_retry", [c.activity_type for c in short.capacity.unscheduled])


def session(session_id, document_id, activity, start, minutes, status="scheduled", reason="new_material"):
    begin = datetime.fromisoformat(start)
    return {"session_id": session_id, "document_id": document_id, "activity_type": activity,
            "scheduled_start": begin.isoformat(), "scheduled_end": (begin + timedelta(minutes=minutes)).isoformat(),
            "duration_minutes": minutes, "status": status, "reason": reason, "artifact_id": None}


class BalancedAdaptationTests(unittest.TestCase):
    NOW = datetime(2026, 9, 24, 12, 0)
    QUIZ_THIS_MORNING = "2026-09-24T10:00:00+00:00"

    def propose(self, trigger, materials, sessions, availability=ADAPT_EVENINGS, config=None):
        busy = tuple(s for s in sessions if s["status"] in ("scheduled", "in_progress", "completed")
                     and s["scheduled_start"][:10] >= self.NOW.date().isoformat())
        ctx = AdaptationContext(trigger=trigger, now=self.NOW, utc_offset=timedelta(0), materials=tuple(materials),
                                plan_sessions=tuple(sessions), availability=tuple(availability), busy_sessions=busy)
        return propose_adaptation(ctx, config) if config else propose_adaptation(ctx)

    def test_after_a_low_quiz_review_and_retry_land_on_different_days(self):
        state = make_state("mkt", cards=10, percentage=40.0, completed_at=self.QUIZ_THIS_MORNING)
        result = self.propose(AdaptationTrigger("quiz_completed", document_id="mkt"), [material(state)], [])
        added = [(a.activity_type, a.scheduled_start[:10], a.duration_minutes) for a in result.added]
        self.assertEqual(added, [("review", "2026-09-24", 30), ("quiz_retry", "2026-09-25", 30)])

    def test_after_a_strong_quiz_nothing_is_added_or_removed(self):
        state = make_state("mkt", cards=10, percentage=90.0, completed_at=self.QUIZ_THIS_MORNING)
        planned = [session("retry", "mkt", "quiz_retry", "2026-09-25T18:00:00", 35, reason="low_quiz_score")]
        result = self.propose(AdaptationTrigger("quiz_completed", document_id="mkt"), [material(state)], planned)
        self.assertEqual((result.added, result.moved, result.cancelled, result.unchanged_count), ((), (), (), 1))

    def test_new_material_after_a_deadline_change_is_paced_not_crammed(self):
        state = make_state("mkt")
        mat = material(state, "2026-10-10")
        result = self.propose(AdaptationTrigger("deadline_changed", document_id="mkt"), [mat], [])
        learn = [day_of(a.scheduled_start) for a in result.added if a.reason_code != "final_review"]
        self.assertEqual(len(set(learn)), 3)
        self.assertGreaterEqual((learn[-1] - learn[0]).days, 4)
        self.assertTrue(all(day_of(a.scheduled_start) < date(2026, 10, 10) for a in result.added))

    def test_target_date_paces_adaptation_sooner(self):
        mat = material(make_state("mkt"))
        mat.material["target_date"] = "2026-09-27"
        result = self.propose(AdaptationTrigger("deadline_changed", document_id="mkt"), [mat], [])
        self.assertTrue(result.added)
        self.assertLessEqual(max(a.scheduled_start[:10] for a in result.added), "2026-09-28")

    def test_missed_session_replacement_avoids_a_day_the_document_already_studies(self):
        mat = material(make_state("stats", summary=True, cards=8))
        sessions = [session("missed", "stats", "flashcards", "2026-09-24T09:00:00", 20),
                    session("other", "stats", "quiz", "2026-09-27T18:00:00", 35)]
        result = self.propose(AdaptationTrigger("session_missed", session_id="missed"), [mat],
                              sessions + [session("busy", "stats", "review", "2026-09-24T18:00:00", 20, status="completed")])
        self.assertEqual([(a.activity_type, a.scheduled_start[:10]) for a in result.added], [("flashcards", "2026-09-25")])
        self.assertEqual((result.moved, result.cancelled), ((), ()))     # the planned quiz stays put

    def test_accepted_sessions_keep_their_length_and_google_busy_time_is_respected(self):
        state = make_state("mkt", cards=10, percentage=40.0, completed_at=self.QUIZ_THIS_MORNING)
        planned = [session("cards", "mkt", "flashcards", "2026-09-25T18:00:00", 15, reason="low_quiz_score")]
        google = ({"busy": True, "date": "2026-09-24", "start_at": "18:00", "end_at": "21:00", "is_recurring": False,
                   "day_of_week": None},)
        result = self.propose(AdaptationTrigger("quiz_completed", document_id="mkt"), [material(state)], planned,
                              availability=ADAPT_EVENINGS + google)
        self.assertEqual((result.moved, result.cancelled), ((), ()))      # the 15-minute practice stays as it is
        self.assertEqual(result.unchanged_count, 1)
        self.assertNotIn("2026-09-24", [a.scheduled_start[:10] for a in result.added])   # Google busy all evening
        self.assertEqual([a.activity_type for a in result.added], ["review", "quiz_retry"])
        for a in result.added:
            self.assertFalse(a.scheduled_start < "2026-09-25T18:15:00" and a.scheduled_end > "2026-09-25T18:00:00")


class AdaptationApiTests(PlannerDatabaseMixin, unittest.TestCase):
    """End to end: the preview after a real persisted quiz attempt uses its saved score."""

    def setUp(self):
        self.start_planner_database()
        clock = patch.object(study_plan_api_service, "_utc_now", return_value=datetime(2026, 9, 24, 5, 0, tzinfo=timezone.utc))
        clock.start()
        self.addCleanup(clock.stop)
        self.alice = self.user("Alice")
        self.add_document(self.alice, "mkt", "Marketing")
        self.client = TestClient(app)
        self.assertEqual(self.client.post("/api/auth/login", json={"email": "alice-planner@example.com",
                                                                   "password": "long-password-x"}).status_code, 200)
        for day in range(7):
            self.client.post("/api/planner/availability", json={"start_at": "18:00", "end_at": "21:00",
                                                                "is_recurring": True, "day_of_week": day})
        self.plan = self.client.post("/api/planner/plans", json={"title": "Exams"}).json()
        self.client.post(f"/api/planner/plans/{self.plan['plan_id']}/materials", json={"document_id": "mkt"})

    def test_quiz_completed_preview_uses_saved_results(self):
        self.add_summary(self.alice, "mkt")
        self.add_quiz(self.alice, "mkt", "q1")
        self.add_attempt(self.alice, "mkt", "q1", score=5, answered=10, completed=True,
                         completed_at="2026-09-24T04:00:00+00:00")
        body = self.client.post(f"/api/planner/plans/{self.plan['plan_id']}/adaptation/preview", json={
            "trigger": {"kind": "quiz_completed", "document_id": "mkt", "quiz_id": "q1"}, "utc_offset_minutes": 0,
            "local_now": "2026-09-24T12:00:00"}).json()
        self.assertEqual([(a["activity_type"], a["duration_minutes"]) for a in body["added"]],
                         [("review", 30), ("quiz_retry", 30)])   # only the missing Review and Quiz Retry
        self.assertIn("50%", body["added"][0]["message"])
        self.assertEqual(study_planner_store.list_sessions(self.alice, plan_id=self.plan["plan_id"]), [])   # preview only


if __name__ == "__main__":
    unittest.main()
