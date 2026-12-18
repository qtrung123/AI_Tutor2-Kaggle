"""Study Preferences (per user, persisted) and manual scheduling control (Task 5).

- GET/PUT/DELETE /api/planner/preferences: defaults until saved, validation, reload, per-user isolation;
- the saved daily target, break and activity lengths are what Auto Plan, adaptation and
  live candidates actually use -- saving never changes an existing session;
- POST /api/planner/sessions/{id}/reschedule with target_start / duration_minutes: the learner's own
  date, time and length, validated against other sessions, Google Calendar busy time, availability
  and the deadline; a refused change writes nothing; a saved one is kept by adaptation.
"Now" is Mon 2026-09-28 08:00 (UTC offset 0).
"""

import unittest
from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

from fastapi.testclient import TestClient
from planner_fixtures import PlannerDatabaseMixin
from test_study_scheduler import make_state, material, minute_of, weekly

from backend import google_calendar_sync, study_plan_api_service, study_planner_store, study_preferences
from backend.main import app
from backend.study_adaptation import AdaptationContext, AdaptationTrigger, propose_adaptation
from backend.study_scheduler import DEFAULT_CONFIG

UTC_NOW = datetime(2026, 9, 28, 1, 0, tzinfo=timezone.utc)
LOCAL_NOW = "2026-09-28T08:00:00"
BODY = {"utc_offset_minutes": 0, "local_now": LOCAL_NOW}


class PlannerApiCase(PlannerDatabaseMixin, unittest.TestCase):
    def setUp(self):
        self.start_planner_database()
        clock = patch.object(study_plan_api_service, "_utc_now", return_value=UTC_NOW)
        clock.start()
        self.addCleanup(clock.stop)
        self.alice = self.user("Alice")
        self.bob = self.user("Bob")
        for doc, title in (("mkt", "Marketing"), ("stats", "Statistics"), ("pbi", "PowerBI")):
            self.add_document(self.alice, doc, title)
        self.client = self.login("alice")

    def login(self, name):
        client = TestClient(app)
        response = client.post("/api/auth/login", json={"email": f"{name}-planner@example.com", "password": "long-password-x"})
        self.assertEqual(response.status_code, 200, response.text)
        return client

    def evenings(self, days=range(7), start="18:00", end="22:00"):
        for day in days:
            self.client.post("/api/planner/availability", json={"start_at": start, "end_at": end,
                                                                "is_recurring": True, "day_of_week": day})

    def plan(self, *materials):
        plan = self.client.post("/api/planner/plans", json={"title": "Exams"}).json()
        for document_id, deadline in materials:
            body = {"document_id": document_id, **({"deadline": deadline} if deadline else {})}
            self.assertEqual(self.client.post(f"/api/planner/plans/{plan['plan_id']}/materials", json=body).status_code, 201)
        return plan

    def preview(self, plan):
        response = self.client.post(f"/api/planner/plans/{plan['plan_id']}/preview", json=BODY)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def put(self, client=None, **body):
        return (client or self.client).put("/api/planner/preferences", json=body)


class PreferencesApiTests(PlannerApiCase):
    def test_a_saved_length_for_the_removed_light_review_is_dropped(self):
        # Saved before the planner stopped scheduling light spaced reviews: still loads and saves.
        study_planner_store.save_study_preferences(self.alice, 90, 20, "balanced",
                                                   '{"light_review": 25, "review": 40}')
        prefs = self.client.get("/api/planner/preferences").json()
        self.assertNotIn("light_review", prefs["durations"])
        self.assertEqual(prefs["durations"]["review"], 40)
        saved = self.put(break_minutes=15)
        self.assertEqual(saved.status_code, 200, saved.text)
        self.assertNotIn("light_review", saved.json()["durations"])

    def test_defaults_until_saved(self):
        prefs = self.client.get("/api/planner/preferences").json()
        self.assertEqual({k: prefs[k] for k in ("daily_target_minutes", "break_minutes", "saved")},
                         {"daily_target_minutes": 90, "break_minutes": 20, "saved": False})
        self.assertNotIn("strategy", prefs)              # Balanced is not a choice
        self.assertEqual(prefs["durations"], {"summary": 45, "flashcards": 20, "quiz": 35, "quiz_retry": 30, "review": 30,
                                              "written_quiz": 20, "final_review": 45})
        self.assertEqual(prefs["options"]["daily_target_minutes"], [60, 90, 120, 180])
        self.assertEqual(prefs["options"]["break_minutes"], [5, 10, 15, 20, 30])
        self.assertNotIn("strategy", prefs["options"])
        # The planner's standard rules: the scheduler's defaults with combined sessions switched on.
        self.assertIs(study_preferences.scheduler_config(self.alice), study_preferences.PLANNER_CONFIG)
        self.assertEqual(replace(study_preferences.PLANNER_CONFIG, combine_sessions=False), DEFAULT_CONFIG)

    def test_save_reload_merge_and_reset(self):
        saved = self.put(daily_target_minutes=120, break_minutes=10, durations={"summary": 60, "quiz": 40})
        self.assertEqual(saved.status_code, 200, saved.text)
        # A fresh session (as after a reload / a new login) reads the same values from the database.
        again = self.login("alice").get("/api/planner/preferences").json()
        self.assertEqual({k: again[k] for k in ("daily_target_minutes", "break_minutes", "saved")},
                         {"daily_target_minutes": 120, "break_minutes": 10, "saved": True})
        self.assertEqual((again["durations"]["summary"], again["durations"]["quiz"], again["durations"]["flashcards"]), (60, 40, 20))
        # Only the fields sent change; durations merge per activity.
        merged = self.put(durations={"flashcards": 25}).json()
        self.assertEqual((merged["daily_target_minutes"], merged["durations"]["summary"], merged["durations"]["flashcards"]),
                         (120, 60, 25))
        reset = self.client.delete("/api/planner/preferences").json()
        self.assertEqual((reset["saved"], reset["daily_target_minutes"], reset["durations"]["summary"]), (False, 90, 45))

    def test_invalid_values_are_refused_with_the_field_and_nothing_is_saved(self):
        cases = [({"daily_target_minutes": 75}, "daily_target_minutes"), ({"break_minutes": 25}, "break_minutes"),
                 ({"durations": {"summary": 15}}, "durations.summary"),
                 ({"durations": {"quiz": 42}}, "durations.quiz"), ({"durations": {"juggling": 30}}, "durations.juggling"),
                 ({"daily_target_minutes": 60, "durations": {"final_review": 75}}, "durations.final_review")]
        for body, field in cases:
            with self.subTest(body=body):
                response = self.put(**body)
                self.assertEqual(response.status_code, 400, response.text)
                self.assertEqual((response.json()["detail"]["code"], response.json()["detail"]["field"]), ("invalid_preference", field))
        self.assertIn("at least 20 minutes", self.put(durations={"summary": 15}).json()["detail"]["message"])
        self.assertEqual(self.put(colour="blue").status_code, 422)
        self.assertFalse(self.client.get("/api/planner/preferences").json()["saved"])

    def test_preferences_are_per_user(self):
        self.put(daily_target_minutes=180, durations={"summary": 90})
        bob = self.login("bob").get("/api/planner/preferences").json()
        self.assertEqual((bob["daily_target_minutes"], bob["durations"]["summary"], bob["saved"]), (90, 45, False))
        with TestClient(app) as anonymous:
            self.assertEqual(anonymous.get("/api/planner/preferences").status_code, 401)


class PreferencesAppliedTests(PlannerApiCase):
    def day_sessions(self, sessions):
        by_day = defaultdict(list)
        for s in sessions:
            by_day[s["scheduled_start"][:10]].append(s)
        return {day: sorted(items, key=lambda s: s["scheduled_start"]) for day, items in by_day.items()}

    def test_auto_plan_uses_the_saved_lengths_break_and_daily_target(self):
        self.evenings()
        plan = self.plan(("mkt", "2026-10-02"), ("stats", "2026-10-02"))
        self.put(daily_target_minutes=120, break_minutes=10, durations={"summary": 50, "flashcards": 25, "quiz": 40})
        sessions = self.preview(plan)["sessions"]
        lengths = {s["activity_type"]: s["duration_minutes"] for s in sessions
                   if s["reason"]["code"] != "final_review" and not s["steps"]}
        self.assertEqual(lengths["quiz"], 40)
        # Summary + flashcards share one combined session of 30-40 minutes (its own split, not the per-activity lengths).
        combined = [s for s in sessions if s["steps"]]
        self.assertTrue(combined)
        for session in combined:
            self.assertTrue(30 <= session["duration_minutes"] <= 40)
            self.assertEqual(sum(step["duration_minutes"] for step in session["steps"]), session["duration_minutes"])
        days = self.day_sessions(sessions)
        # Combined sessions need fewer minutes, so no day has to go past 90: the saved 120 is what applies.
        self.assertEqual(study_preferences.scheduler_config(self.alice).daily_target_minutes, 120)
        for items in days.values():
            self.assertLessEqual(sum(s["duration_minutes"] for s in items), 120)
            gaps = [minute_of(b["scheduled_start"]) - minute_of(a["scheduled_end"]) for a, b in zip(items, items[1:])]
            self.assertTrue(all(gap >= 10 for gap in gaps), gaps)
        all_gaps = [minute_of(b["scheduled_start"]) - minute_of(a["scheduled_end"])
                    for items in days.values() for a, b in zip(items, items[1:])]
        self.assertIn(10, all_gaps)   # the learner's 10-minute break, not the 20-minute default

    def test_a_strategy_saved_earlier_is_ignored_and_balanced_is_used(self):
        self.evenings()
        plan = self.plan(("mkt", "2026-10-09"), ("stats", None))
        balanced = self.preview(plan)["sessions"]
        # A row saved by the old settings (Finish Early / Deadline Priority) loads and plans as Balanced.
        for legacy in ("finish_early", "deadline_priority"):
            with self.subTest(strategy=legacy):
                study_planner_store.save_study_preferences(self.alice, 90, 20, legacy, "{}")
                prefs = self.client.get("/api/planner/preferences")
                self.assertEqual(prefs.status_code, 200, prefs.text)
                self.assertNotIn("strategy", prefs.json())
                self.assertEqual(study_preferences.scheduler_config(self.alice),
                                 study_preferences.config_from(study_preferences.DEFAULTS))
                self.assertEqual(self.preview(plan)["sessions"], balanced)
                # Saving other settings works and stores Balanced.
                self.assertEqual(self.put(break_minutes=20).status_code, 200)
                self.assertEqual(study_planner_store.get_study_preferences(self.alice)["strategy"], "balanced")
        # A page loaded before this change may still send a strategy: accepted and ignored.
        old_client = self.put(strategy="finish_early", daily_target_minutes=120)
        self.assertEqual(old_client.status_code, 200, old_client.text)
        self.assertEqual(old_client.json()["daily_target_minutes"], 120)
        self.assertEqual(study_planner_store.get_study_preferences(self.alice)["strategy"], "balanced")

    def test_saving_preferences_never_changes_accepted_sessions(self):
        self.evenings()
        plan = self.plan(("mkt", None))
        confirmed = self.client.post(f"/api/planner/plans/{plan['plan_id']}/confirm", json=BODY)
        self.assertEqual(confirmed.status_code, 201, confirmed.text)
        before = study_planner_store.list_sessions(self.alice, plan_id=plan["plan_id"])
        self.put(daily_target_minutes=60, break_minutes=5, durations={"summary": 30})
        self.assertEqual(study_planner_store.list_sessions(self.alice, plan_id=plan["plan_id"]), before)

    def test_adaptation_and_live_candidates_use_the_saved_lengths(self):
        self.evenings()
        plan = self.plan(("mkt", None))
        self.client.post(f"/api/planner/plans/{plan['plan_id']}/confirm", json=BODY)
        self.put(durations={"review": 40, "quiz_retry": 25})
        self.add_quiz(self.alice, "mkt", "q1")
        self.add_attempt(self.alice, "mkt", "q1", score=4, answered=10, completed=True, completed_at="2026-09-28T07:00:00+00:00")
        proposal = self.client.post(f"/api/planner/plans/{plan['plan_id']}/adaptation/preview", json={
            "trigger": {"kind": "quiz_completed", "document_id": "mkt", "quiz_id": "q1"}, **BODY}).json()
        # The planned flashcards session already counts as the weak-topic review (kept with its own
        # length); what is added uses the learner's lengths.
        added = {a["activity_type"]: a["duration_minutes"] for a in proposal["added"]}
        self.assertEqual(added["quiz_retry"], 25)
        candidates = self.client.get(f"/api/planner/plans/{plan['plan_id']}/candidates",
                                     params={"utc_offset_minutes": 0, "local_now": LOCAL_NOW}).json()
        lengths = {c["activity_type"]: c["estimated_minutes"] for c in candidates}
        # The plan's review after the first quiz is still scheduled, so the retry is what is left.
        self.assertEqual(lengths.get("quiz_retry"), 25)
        self.assertEqual(study_preferences.scheduler_config(self.alice).durations["review"], 40)


class ManualEditTests(PlannerApiCase):
    def setUp(self):
        super().setUp()
        self.evenings(start="18:00", end="22:00")
        self.plan_row = self.plan(("mkt", "2026-10-09"), ("stats", None))
        confirmed = self.client.post(f"/api/planner/plans/{self.plan_row['plan_id']}/confirm", json=BODY)
        self.assertEqual(confirmed.status_code, 201, confirmed.text)
        self.sessions = sorted(confirmed.json()["sessions"], key=lambda s: s["scheduled_start"])

    def edit(self, session, **body):
        return self.client.post(f"/api/planner/sessions/{session['session_id']}/reschedule", json={**BODY, **body})

    def saved(self):
        return study_planner_store.list_sessions(self.alice, plan_id=self.plan_row["plan_id"])

    def test_change_date_time_and_length(self):
        first = self.sessions[0]
        response = self.edit(first, target_start="2026-10-01T20:15:00", duration_minutes=60)
        self.assertEqual(response.status_code, 200, response.text)
        moved = response.json()["session"]
        self.assertEqual((moved["scheduled_start"], moved["scheduled_end"], moved["duration_minutes"], moved["manual_edit"]),
                         ("2026-10-01T20:15:00", "2026-10-01T21:15:00", 60, True))
        self.assertEqual(study_planner_store.get_session(self.alice, first["session_id"])["status"], "rescheduled")
        # Length only: same start, new length.
        resized = self.edit(moved, duration_minutes=30).json()["session"]
        self.assertEqual((resized["scheduled_start"], resized["duration_minutes"], resized["manual_edit"]),
                         ("2026-10-01T20:15:00", 30, True))
        # A plain drag is the learner's choice too.
        dragged = self.edit(self.sessions[1], target_start="2026-10-02T18:00:00").json()["session"]
        self.assertEqual((dragged["duration_minutes"], dragged["manual_edit"]), (self.sessions[1]["duration_minutes"], True))

    def test_conflicting_changes_are_refused_with_a_clear_reason_and_write_nothing(self):
        first, second = self.sessions[0], self.sessions[1]
        before = self.saved()
        busy = [{"busy": True, "date": "2026-10-03", "start_at": "18:00", "end_at": "20:00", "is_recurring": False,
                 "day_of_week": None}]

        def with_google(owner_id, availability, now, offset):
            return list(availability) + busy, []

        cases = [
            ({"target_start": second["scheduled_start"]}, "slot_taken", "already taken by another session"),
            ({"target_start": "2026-10-03T18:30:00"}, "calendar_busy", "busy in your Google Calendar"),
            ({"target_start": "2026-10-12T18:00:00"}, "after_deadline", "after this material's deadline"),
            ({"target_start": "2026-10-01T10:00:00"}, "outside_availability", "inside your available hours"),
            ({"target_start": "2026-09-27T18:00:00"}, "slot_in_past", "already passed"),
            ({"duration_minutes": 15}, "session_too_short", "at least 20 minutes"),
            ({"duration_minutes": 300}, "session_too_long", "at most 180 minutes"),
            ({"target_start": "2026-10-01T21:30:00", "duration_minutes": 60}, "outside_availability", "available hours"),
        ]
        mkt_first = next(s for s in self.sessions if s["document_id"] == "mkt")
        with patch.object(google_calendar_sync, "planner_availability", side_effect=with_google):
            for body, code, text in cases:
                with self.subTest(code=code, body=body):
                    target = mkt_first if code == "after_deadline" else first
                    response = self.edit(target, **body)
                    self.assertEqual(response.status_code, 409, response.text)
                    self.assertEqual(response.json()["detail"]["code"], code)
                    self.assertIn(text, response.json()["detail"]["message"])
        self.assertEqual(self.saved(), before)

    def test_adaptation_never_moves_or_cancels_a_hand_edited_session(self):
        quiz = next(s for s in self.sessions if s["document_id"] == "mkt" and s["activity_type"] == "quiz")
        edited = self.edit(quiz, target_start="2026-10-07T21:00:00", duration_minutes=50).json()["session"]
        # A deadline change would normally re-plan Marketing's sessions.
        self.client.patch(f"/api/planner/plans/{self.plan_row['plan_id']}/materials/"
                          f"{study_planner_store.get_plan_material(self.alice, self.plan_row['plan_id'], 'mkt')['material_id']}",
                          json={"deadline": "2026-10-05"})
        proposal = self.client.post(f"/api/planner/plans/{self.plan_row['plan_id']}/adaptation/apply", json={
            "trigger": {"kind": "deadline_changed", "document_id": "mkt"}, "confirm": True, **BODY}).json()
        touched = {m["session_id"] for m in proposal["moved"]} | {c["session_id"] for c in proposal["cancelled"]}
        self.assertNotIn(edited["session_id"], touched)
        kept = study_planner_store.get_session(self.alice, edited["session_id"])
        self.assertEqual((kept["status"], kept["scheduled_start"], kept["duration_minutes"]),
                         ("scheduled", "2026-10-07T21:00:00", 50))
        self.assertIn("manual_session_conflict", [w["code"] for w in proposal["warnings"]])   # now after the deadline


class ManualSessionEngineTests(unittest.TestCase):
    NOW = datetime(2026, 9, 24, 12, 0)
    EVENINGS = weekly(*((d, "18:00", "21:00") for d in range(7)))

    def session(self, session_id, activity, start, minutes, manual=False, reason="new_material"):
        begin = datetime.fromisoformat(start)
        return {"session_id": session_id, "document_id": "mkt", "activity_type": activity, "scheduled_start": start,
                "scheduled_end": (begin + timedelta(minutes=minutes)).isoformat(), "duration_minutes": minutes,
                "status": "scheduled", "reason": reason, "artifact_id": None, "manual_edit": manual}

    def propose(self, trigger, state, sessions, availability=EVENINGS, deadline=None):
        ctx = AdaptationContext(trigger=trigger, now=self.NOW, utc_offset=timedelta(0),
                                materials=(material(state, deadline),), plan_sessions=tuple(sessions),
                                availability=tuple(availability), busy_sessions=tuple(sessions))
        return propose_adaptation(ctx)

    def test_an_unneeded_manual_session_is_kept_not_cancelled(self):
        # No quiz score: a quiz retry is not needed. A (confirmed) deadline change withdraws the
        # automatic one but keeps the one the learner set by hand.
        sessions = [self.session("mine", "quiz_retry", "2026-09-25T18:00:00", 25, manual=True),
                    self.session("auto", "quiz_retry", "2026-09-26T18:00:00", 25)]
        result = self.propose(AdaptationTrigger("deadline_changed", document_id="mkt"), make_state("mkt"), sessions)
        self.assertEqual([c.session_id for c in result.cancelled], ["auto"])
        # A quiz score never cancels anything, manual or not.
        state = make_state("mkt", cards=10, percentage=95.0, completed_at="2026-09-24T10:00:00+00:00")
        after_quiz = self.propose(AdaptationTrigger("quiz_completed", document_id="mkt"), state, sessions)
        self.assertEqual((after_quiz.cancelled, after_quiz.moved, after_quiz.added), ((), (), ()))

    def test_availability_change_warns_about_a_manual_session_instead_of_moving_it(self):
        sessions = [self.session("mine", "summary", "2026-09-25T18:00:00", 45, manual=True),
                    self.session("auto", "flashcards", "2026-09-26T18:00:00", 20)]
        later = weekly(*((d, "19:00", "21:00") for d in range(7)))   # 18:00 is no longer available
        result = self.propose(AdaptationTrigger("availability_changed"), make_state("mkt"), sessions, availability=later)
        self.assertEqual([m.session_id for m in result.moved], ["auto"])
        self.assertEqual([(w["code"], w["session_id"]) for w in result.warnings], [("manual_session_conflict", "mine")])
        self.assertIn("stays as it is", " ".join(result.reasons))


if __name__ == "__main__":
    unittest.main()
