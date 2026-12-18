"""Phase 4 of model-isolated learning: the model-aware Study Planner.

A plan stores the model it was created for; planning, adaptation, session tools and quiz completion
use only that model's work. One active plan per document across all models; a confirm never
overlaps committed time. Plans created before plans had a model keep model_id NULL and plan from
every model's work, exactly as before. Reading progress for another model never writes anything."""

import sqlite3
import unittest
from contextlib import closing
from unittest.mock import patch

from fastapi.testclient import TestClient

from planner_fixtures import HASH, PlannerDatabaseMixin
from backend import flashcard_store, quiz_store, study_plan_api_service, study_planner_service, study_planner_store, summary_store
from backend.flashcard_service import FLASHCARD_VERSION
from backend.main import app
from backend.summary_service import SUMMARY_VERSION

QWEN, GEMMA = "qwen-2.5-7b", "gemma3-12b"
NOW = "2026-09-24T12:00:00"


class ModelAwarePlannerTests(PlannerDatabaseMixin, unittest.TestCase):
    def setUp(self):
        self.start_planner_database()
        self.alice = self.user("Alice")
        for document_id in ("doc", "other"):
            self.add_document(self.alice, document_id, document_id.title())
        self.client = TestClient(app)
        response = self.client.post("/api/auth/login", json={"email": "alice-planner@example.com", "password": "long-password-x"})
        self.assertEqual(response.status_code, 200, response.text)
        # Only Gemma has studied "doc": a summary, cards and a weak quiz.
        summary_store.save_summary({"owner_id": self.alice, "document_id": "doc", "document_hash": HASH,
                                    "summary_version": SUMMARY_VERSION, "model_id": GEMMA, "runtime_model": "r"}, [], {}, {})
        flashcard_store.save_flashcards({"owner_id": self.alice, "document_id": "doc", "document_hash": HASH,
                                         "flashcard_version": FLASHCARD_VERSION, "model_id": GEMMA, "runtime_model": "r"},
                                        [{"front": f"Q{i}", "back": f"A{i}"} for i in range(5)])
        self.quiz("q-gemma", GEMMA, score=3)

    # ---- helpers ----------------------------------------------------------------------------------
    def quiz(self, quiz_id, model_id, score=None, document_id="doc"):
        self.add_quiz(self.alice, document_id, quiz_id)
        with quiz_store._connect() as connection:
            connection.execute("UPDATE quizzes SET model_id=?, planner_version='study_units' WHERE quiz_id=?", (model_id, quiz_id))
        if score is not None:
            self.add_attempt(self.alice, document_id, quiz_id, score=score, answered=10, completed=True)

    def api_plan(self, model_id=None, title="Exams", status=201):
        body = {"title": title, **({"model_id": model_id} if model_id else {})}
        response = self.client.post("/api/planner/plans", json=body)
        self.assertEqual(response.status_code, status, response.text)
        return response.json()

    def add(self, plan, document_id="doc"):
        return self.client.post(f"/api/planner/plans/{plan['plan_id']}/materials", json={"document_id": document_id})

    def quiz_session(self, plan, status="in_progress", artifact_id=None, hour=10):
        row = study_planner_store.create_session(self.alice, plan["plan_id"], {
            "document_id": "doc", "activity_type": "quiz", "scheduled_start": f"2026-09-24T{hour}:00:00",
            "scheduled_end": f"2026-09-24T{hour}:30:00", "duration_minutes": 30, "reason": "new_material",
            "artifact_id": artifact_id})
        if status == "in_progress":
            study_planner_store.update_session(self.alice, row["session_id"], {"status": "in_progress"})
        return row

    def legacy_plan(self, title="Old plan", document_id="doc"):
        """A plan saved before plans recorded a model: a pre-Phase-4 row (model_id NULL)."""
        plan = study_planner_store.create_plan(self.alice, title)
        with closing(sqlite3.connect(study_planner_store.DATABASE_PATH)) as connection, connection:
            connection.execute("UPDATE study_plans SET model_id=NULL WHERE plan_id=?", (plan["plan_id"],))
        study_planner_store.add_material(self.alice, plan["plan_id"], document_id)
        return study_planner_store.get_plan(self.alice, plan["plan_id"])

    def attempt_of(self, quiz_id):
        return {"completed": True, "quiz_id": quiz_id, "attempt_id": f"att-{quiz_id}"}

    def all_sessions(self):
        return [(s["session_id"], s["status"], s["scheduled_start"]) for s in study_planner_store.list_sessions(self.alice)]

    # ---- plan model -------------------------------------------------------------------------------
    def test_a_new_plan_persists_the_selected_model(self):
        plan = self.api_plan(QWEN)
        self.assertEqual(plan["model_id"], QWEN)
        self.assertEqual(self.client.get(f"/api/planner/plans/{plan['plan_id']}").json()["model_id"], QWEN)
        self.assertEqual(self.client.get("/api/planner/plans").json()[0]["model_id"], QWEN)
        self.assertEqual(self.client.post("/api/planner/plans", json={"title": "X", "model_id": "nope"}).status_code, 400)
        # Every new plan has a model: the default one when none is given.
        self.assertEqual(study_planner_store.create_plan(self.alice, "Store plan", status="paused")["model_id"], QWEN)
        self.assertEqual(self.api_plan(title="No model given")["model_id"], QWEN)
        # The model is fixed: a plan update cannot change it.
        self.assertEqual(self.client.patch(f"/api/planner/plans/{plan['plan_id']}", json={"model_id": GEMMA}).status_code, 422)

    def test_legacy_plans_are_migrated_without_being_assigned_a_model(self):
        legacy = self.legacy_plan()
        session = self.quiz_session(legacy, status="scheduled")
        with closing(sqlite3.connect(study_planner_store.DATABASE_PATH)) as connection, connection:   # the pre-Phase-4 schema
            connection.execute("ALTER TABLE study_plans DROP COLUMN model_id")
        study_planner_store.initialize_study_planner_store()
        study_planner_store.initialize_study_planner_store()   # idempotent
        self.assertIsNone(study_planner_store.get_plan(self.alice, legacy["plan_id"])["model_id"])
        self.assertEqual(study_planner_store.get_session(self.alice, session["session_id"])["status"], "scheduled")

    def test_a_legacy_plan_never_mixes_models_and_keeps_its_sessions(self):
        legacy = self.legacy_plan()
        self.quiz("q-qwen", QWEN, score=9)          # Qwen 90%, Gemma 30%: mixing them would hide a weak result
        body = {"utc_offset_minutes": 0, "local_now": NOW}
        base = f"/api/planner/plans/{legacy['plan_id']}"
        # Never planned, confirmed or adapted: that would use every model's results together.
        with self.assertRaises(study_planner_service.PlanModelRequiredError):
            study_planner_service.build_scheduling_context(self.alice, legacy["plan_id"])
        for path, payload in (("/preview", body), ("/confirm", body), ("/candidates?utc_offset_minutes=0", None),
                              ("/adaptation/preview", {**body, "trigger": {"kind": "availability_changed"}}),
                              ("/adaptation/apply", {**body, "confirm": True,
                                                     "trigger": {"kind": "quiz_completed", "document_id": "doc", "quiz_id": "q-qwen"}})):
            response = (self.client.get(base + path) if payload is None else self.client.post(base + path, json=payload))
            self.assertEqual((response.status_code, response.json()["detail"]["code"]), (400, "plan_model_required"), path)
        self.assertEqual(self.all_sessions(), [])        # nothing was planned
        # With a confirmed session (a confirm is then "already confirmed"), adaptation still changes nothing.
        session = self.quiz_session(legacy, status="scheduled", hour=18)
        before = self.all_sessions()
        for trigger in ({"kind": "availability_changed"}, {"kind": "session_skipped", "session_id": session["session_id"]}):
            response = self.client.post(f"{base}/adaptation/apply", json={**body, "confirm": True, "trigger": trigger})
            self.assertEqual(response.json()["detail"]["code"], "plan_model_required")
        self.assertEqual(self.all_sessions(), before)     # its confirmed sessions are untouched
        # Its progress is one model's (the selected one, else the default), never a mix.
        for model_id, expected in ((GEMMA, 30.0), (QWEN, 90.0), (None, 90.0)):
            query = f"?utc_offset_minutes=0{'&model_id=' + model_id if model_id else ''}"
            progress = self.client.get(f"{base}/progress{query}").json()
            self.assertEqual((progress["model_id"], progress["documents"][0]["latest_quiz_percentage"]), (None, expected))
        # Its sessions still start, with the learner's selected model's work.
        started = self.client.post(f"/api/planner/sessions/{session['session_id']}/start",
                                   json={**body, "model_id": GEMMA}).json()
        self.assertEqual((started["model_id"], started["artifact_available"]), (None, True))
        # Replacing it is the learner's explicit choice: archive (nothing deleted), then a new plan.
        self.assertEqual(self.add(self.api_plan(QWEN, title="Replacement")).status_code, 409)   # still holds the document
        self.client.patch(base, json={"status": "archived"})
        replacement = self.api_plan(QWEN, title="Replacement 2")
        self.assertEqual(self.add(replacement).status_code, 201)
        self.assertEqual(len(study_planner_store.list_sessions(self.alice, plan_id=legacy["plan_id"])), 1)

    # ---- planning uses the plan's model only ------------------------------------------------------
    def test_planning_reads_only_the_plans_models_work(self):
        qwen_plan = self.api_plan(QWEN)
        self.add(qwen_plan)
        state = study_planner_service.build_scheduling_context(self.alice, qwen_plan["plan_id"]).materials[0].state
        self.assertEqual((state.summary.available, state.flashcards.card_count, state.quiz.quiz_count), (False, 0, 0))
        self.assertEqual(state.learning_state, "new")                    # Gemma's 30% is not this plan's score
        progress = self.client.get(f"/api/planner/plans/{qwen_plan['plan_id']}/progress?utc_offset_minutes=0").json()
        self.assertEqual(progress["model_id"], QWEN)
        self.assertIsNone(progress["documents"][0]["latest_quiz_percentage"])

        study_planner_store.update_plan(self.alice, qwen_plan["plan_id"], {"status": "archived"})
        gemma_plan = self.api_plan(GEMMA)
        self.add(gemma_plan)
        state = study_planner_service.build_scheduling_context(self.alice, gemma_plan["plan_id"]).materials[0].state
        self.assertEqual((state.summary.available, state.flashcards.card_count, state.learning_state), (True, 5, "needs_review"))

    def test_sessions_open_with_the_plans_model_and_its_artifacts(self):
        plan = self.api_plan(QWEN)
        self.add(plan)
        row = study_planner_store.create_session(self.alice, plan["plan_id"], {
            "document_id": "doc", "activity_type": "summary", "scheduled_start": "2026-09-24T13:00:00",
            "scheduled_end": "2026-09-24T13:30:00", "duration_minutes": 30, "reason": "new_material"})
        started = self.client.post(f"/api/planner/sessions/{row['session_id']}/start",
                                   json={"utc_offset_minutes": 0, "local_now": NOW}).json()
        self.assertEqual(started["model_id"], QWEN)
        self.assertEqual((started["tool"], started["artifact_available"]), ("summary", False))   # Gemma's summary is not Qwen's

    # ---- quiz attempts of another model -------------------------------------------------------------
    def test_another_models_quiz_never_completes_a_session(self):
        plan = self.api_plan(QWEN)
        self.add(plan)
        session = self.quiz_session(plan)
        self.quiz("q-gemma-2", GEMMA, score=9)
        self.quiz("q-legacy", None, score=9)
        for quiz_id in ("q-gemma-2", "q-legacy"):
            result = study_plan_api_service.complete_quiz_from_attempt(self.alice, "doc", self.attempt_of(quiz_id),
                                                                      session_id=session["session_id"])
            self.assertEqual((result["status"], result["code"]), ("not_applied", "quiz_model_mismatch"))
            self.assertEqual(study_planner_store.get_session(self.alice, session["session_id"])["status"], "in_progress")
        self.quiz("q-qwen", QWEN, score=9)
        result = study_plan_api_service.complete_quiz_from_attempt(self.alice, "doc", self.attempt_of("q-qwen"),
                                                                  session_id=session["session_id"])
        self.assertEqual(result["status"], "completed")

    def test_a_legacy_plans_confirmed_session_still_completes(self):
        legacy = self.legacy_plan()
        session = self.quiz_session(legacy)
        result = study_plan_api_service.complete_quiz_from_attempt(self.alice, "doc", self.attempt_of("q-gemma"),
                                                                  session_id=session["session_id"])
        self.assertEqual(result["status"], "completed")

    def test_quiz_driven_adaptation_requires_the_quizs_attribution(self):
        plan = self.api_plan(QWEN)
        self.add(plan)
        self.quiz_session(plan, status="scheduled")
        before = self.all_sessions()
        base = f"/api/planner/plans/{plan['plan_id']}/adaptation"
        body = {"utc_offset_minutes": 0, "local_now": NOW}
        missing = self.client.post(f"{base}/apply", json={**body, "confirm": True,
                                                          "trigger": {"kind": "quiz_completed", "document_id": "doc"}})
        self.assertEqual((missing.status_code, missing.json()["detail"]["code"]), (400, "invalid_trigger"))
        self.quiz("q-legacy", None, score=1)          # no recorded model
        self.add_quiz(self.alice, "other", "q-other-doc")
        for quiz_id in ("q-legacy", "q-other-doc", "no-such-quiz"):
            result = self.client.post(f"{base}/apply", json={**body, "confirm": True, "trigger": {
                "kind": "quiz_completed", "document_id": "doc", "quiz_id": quiz_id}}).json()
            self.assertEqual((result["applied"], result["change_count"]), (False, 0), quiz_id)
        self.assertEqual(self.all_sessions(), before)

    def test_a_session_whose_plan_model_is_unavailable_is_not_started(self):
        plan = self.api_plan(GEMMA)
        self.add(plan)
        session = self.quiz_session(plan, status="scheduled", hour=18)
        offered = study_plan_api_service.resolve_generation_model

        def only_qwen(model_id):                        # this deployment no longer offers Gemma
            if model_id == GEMMA:
                raise ValueError("model_id is not an allowed generation model.")
            return offered(model_id)

        with patch.object(study_plan_api_service, "resolve_generation_model", side_effect=only_qwen):
            response = self.client.post(f"/api/planner/sessions/{session['session_id']}/start",
                                        json={"utc_offset_minutes": 0, "local_now": NOW, "model_id": QWEN})
        self.assertEqual(response.status_code, 409, response.text)
        self.assertEqual((response.json()["detail"]["code"], response.json()["detail"]["model_id"]), ("model_unavailable", GEMMA))
        self.assertEqual(study_planner_store.get_session(self.alice, session["session_id"])["status"], "scheduled")

    def test_another_models_quiz_never_triggers_adaptation(self):
        plan = self.api_plan(QWEN)
        self.add(plan)
        self.quiz_session(plan, status="scheduled")
        before = self.all_sessions()
        trigger = {"kind": "quiz_completed", "document_id": "doc", "quiz_id": "q-gemma"}
        body = {"trigger": trigger, "utc_offset_minutes": 0, "local_now": NOW}
        preview = self.client.post(f"/api/planner/plans/{plan['plan_id']}/adaptation/preview", json=body).json()
        self.assertEqual(preview["change_count"], 0)
        self.assertIn("not made with Qwen", preview["reasons"][0])
        applied = self.client.post(f"/api/planner/plans/{plan['plan_id']}/adaptation/apply", json={**body, "confirm": True}).json()
        self.assertEqual((applied["applied"], applied["change_count"]), (False, 0))
        self.assertEqual(self.all_sessions(), before)

    # ---- one active plan per document, no duplicate or overlapping schedules ---------------------
    def test_one_active_plan_per_document_across_models(self):
        qwen_plan = self.api_plan(QWEN)
        self.assertEqual(self.add(qwen_plan).status_code, 201)
        gemma_plan = self.api_plan(GEMMA, title="Gemma plan")
        conflict = self.add(gemma_plan)
        self.assertEqual(conflict.status_code, 409)
        self.assertIn("another active study plan", conflict.json()["detail"])
        self.assertEqual(self.add(gemma_plan, "other").status_code, 201)       # another document is fine
        # Archiving frees the document; re-activating the old plan would then be a duplicate.
        self.client.patch(f"/api/planner/plans/{qwen_plan['plan_id']}", json={"status": "archived"})
        self.assertEqual(self.add(gemma_plan).status_code, 201)
        reactivate = self.client.patch(f"/api/planner/plans/{qwen_plan['plan_id']}", json={"status": "active"})
        self.assertEqual(reactivate.status_code, 409)
        self.assertEqual(study_planner_store.get_plan(self.alice, qwen_plan["plan_id"])["status"], "archived")

    def test_a_confirm_never_overlaps_time_committed_meanwhile(self):
        first = study_planner_store.create_plan(self.alice, "First", model_id=QWEN)
        study_planner_store.add_material(self.alice, first["plan_id"], "doc")
        second = study_planner_store.create_plan(self.alice, "Second", model_id=GEMMA)
        study_planner_store.add_material(self.alice, second["plan_id"], "other")
        window = {"scheduled_start": "2026-09-25T18:00:00", "scheduled_end": "2026-09-25T19:00:00", "duration_minutes": 60,
                  "activity_type": "summary", "reason": "new_material"}
        study_planner_store.confirm_plan_sessions(self.alice, first["plan_id"], [{**window, "document_id": "doc"}])
        overlapping = {**window, "document_id": "other", "scheduled_start": "2026-09-25T18:30:00",
                       "scheduled_end": "2026-09-25T19:30:00"}
        with self.assertRaises(study_planner_store.ScheduleOverlapError):
            study_planner_store.confirm_plan_sessions(self.alice, second["plan_id"], [overlapping])
        self.assertEqual(study_planner_store.list_sessions(self.alice, plan_id=second["plan_id"]), [])   # nothing saved
        after = {**window, "document_id": "other", "scheduled_start": "2026-09-25T19:00:00", "scheduled_end": "2026-09-25T20:00:00"}
        self.assertEqual(len(study_planner_store.confirm_plan_sessions(self.alice, second["plan_id"], [after])["sessions"]), 1)
        with self.assertRaises(study_planner_store.PlanAlreadyConfirmedError):                           # no duplicate confirm
            study_planner_store.confirm_plan_sessions(self.alice, second["plan_id"], [after])

    def test_an_overlap_found_at_confirm_is_a_409_and_saves_nothing(self):
        plan = self.api_plan(QWEN)
        self.add(plan)
        with patch.object(study_planner_store, "confirm_plan_sessions",
                          side_effect=study_planner_store.ScheduleOverlapError("overlap")), \
             patch.object(study_plan_api_service, "_schedule_plan") as schedule:
            proposal = type("P", (), {"to_session_record": lambda self: {"document_id": "doc", "activity_type": "summary",
                                      "scheduled_start": "2026-09-25T18:00:00", "scheduled_end": "2026-09-25T18:30:00",
                                      "duration_minutes": 30, "reason": "new_material"}})()
            result = type("R", (), {"proposals": [proposal], "capacity": None})()
            schedule.return_value = (None, None, result, [], {}, ({}, [], []))
            response = self.client.post(f"/api/planner/plans/{plan['plan_id']}/confirm", json={"utc_offset_minutes": 0})
        self.assertEqual(response.status_code, 409, response.text)
        self.assertEqual(response.json()["detail"]["code"], "schedule_overlap")

    # ---- switching models never modifies plans or sessions -----------------------------------------
    def test_reading_with_another_model_never_changes_confirmed_sessions(self):
        plan = self.api_plan(QWEN)
        self.add(plan)
        self.quiz_session(plan, status="scheduled")
        before = (self.all_sessions(), study_planner_store.get_plan(self.alice, plan["plan_id"]))
        for model_id in (GEMMA, QWEN, GEMMA):
            self.client.get(f"/api/progress/documents/doc?utc_offset_minutes=0&model_id={model_id}")
            self.client.get(f"/api/dashboard?model_id={model_id}")
            self.client.get(f"/api/quizzes?model_id={model_id}")
        self.client.get(f"/api/planner/plans/{plan['plan_id']}/progress?utc_offset_minutes=0")
        self.assertEqual((self.all_sessions(), study_planner_store.get_plan(self.alice, plan["plan_id"])), before)


if __name__ == "__main__":
    unittest.main()
