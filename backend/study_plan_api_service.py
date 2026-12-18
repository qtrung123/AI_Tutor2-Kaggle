"""Study Planner v2 (document-centric) API orchestration: plan/material operations with the
validation the HTTP layer needs, and a read-only schedule preview.

The preview builds a SchedulingContext, runs the deterministic scheduler and serializes the
result without persisting anything; confirm recomputes the same schedule server-side and saves it.
"""

from datetime import date, datetime, timedelta, timezone

from backend import (google_calendar_sync, study_adaptation, study_combined_sessions, study_placement,
                     study_planner_service, study_planner_store, study_progress)
from backend.document_study_state import get_document_study_state
from backend.flashcard_quiz_service import is_flashcard_quiz
from backend.quiz_store import get_quiz_by_id
from backend.indexed_document_store import list_indexed_documents
from backend.model_registry import generation_model_label, resolve_generation_model, view_model_id
from config import DEFAULT_GENERATION_MODEL
from backend.quiz_store import get_quiz_models
from backend import study_preferences
from backend.study_scheduler import DEFAULT_CONFIG, deadline_risks, find_next_slot, plan_schedule
from backend.study_session_duration import SessionDurationError, validate_new_session_minutes
from backend.study_scheduler_contracts import REASON_LABELS, SchedulingContext

# Real civil UTC offsets: UTC-12:00 .. UTC+14:00, always a whole number of quarter hours
# (e.g. +05:30, +05:45, +12:45).
MIN_UTC_OFFSET_MINUTES, MAX_UTC_OFFSET_MINUTES, UTC_OFFSET_STEP_MINUTES = -12 * 60, 14 * 60, 15


class PlanNotFoundError(Exception):
    """Unknown or foreign plan / material / document (HTTP 404)."""


class PlanConflictError(Exception):
    """The request conflicts with existing state, e.g. a duplicate material (HTTP 409)."""


class PlanValidationError(ValueError):
    """A request that cannot be served as-is, with a machine-readable payload (HTTP 400)."""

    def __init__(self, code: str, message: str, **details):
        super().__init__(message)
        self.payload = {"code": code, "message": message, **details}


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _require_plan(owner_id: str, plan_id: str) -> dict:
    plan = study_planner_store.get_plan(owner_id, plan_id)
    if not plan:
        raise PlanNotFoundError("Study plan not found.")
    return plan


def _require_material(owner_id: str, plan_id: str, material_id: str) -> dict:
    _require_plan(owner_id, plan_id)
    material = study_planner_store.get_material(owner_id, material_id)
    if not material or material["plan_id"] != plan_id:
        raise PlanNotFoundError("Plan material not found.")
    return material


def _validate_deadline(deadline: str | None) -> None:
    """Format only. Whether a deadline has passed depends on the learner's local date, which is
    known only at preview time -- so that check lives in preview_plan, not here."""
    if deadline is None:
        return
    try:
        date.fromisoformat(str(deadline))
    except ValueError as error:
        raise ValueError("deadline must be an ISO date (YYYY-MM-DD).") from error


def _validate_utc_offset(utc_offset_minutes: int) -> timedelta:
    minutes = int(utc_offset_minutes)
    if not MIN_UTC_OFFSET_MINUTES <= minutes <= MAX_UTC_OFFSET_MINUTES or minutes % UTC_OFFSET_STEP_MINUTES:
        raise PlanValidationError(
            "invalid_utc_offset",
            "utc_offset_minutes must be a real UTC offset: -720..840 in steps of 15 minutes.",
            utc_offset_minutes=minutes,
        )
    return timedelta(minutes=minutes)


def _effective_availability(owner_id: str, now: datetime, offset: timedelta) -> tuple[list[dict], list[dict]]:
    """(availability, warnings): the learner's availability minus Google Calendar busy time when
    connected (busy rows, see google_calendar_sync). Not connected = exactly the stored rows; Google
    unavailable = the stored rows plus a non-blocking warning."""
    return google_calendar_sync.planner_availability(owner_id, study_planner_store.list_availability(owner_id), now, offset)


def _with_calendar_sync(owner_id: str, response: dict, utc_offset_minutes: int | None = None) -> dict:
    """Mirror the committed planner change into Google Calendar (when connected). A sync failure is
    reported as calendar_sync.status="error" and never undoes the planner action; without a
    connection the response is returned unchanged."""
    outcome = google_calendar_sync.after_planner_change(owner_id, utc_offset_minutes)
    return response if outcome is None else {**response, "calendar_sync": outcome}


def _document_titles(owner_id: str) -> dict[str, str]:
    return {doc["document_id"]: doc["display_name"] or doc["document_id"] for doc in list_indexed_documents(owner_id)}


def _with_titles(owner_id: str, materials: list[dict]) -> list[dict]:
    titles = _document_titles(owner_id)
    return [{**material, "document_title": titles.get(material["document_id"])} for material in materials]


# -- plans --------------------------------------------------------------------

def get_plan_detail(owner_id: str, plan_id: str) -> dict:
    plan = _require_plan(owner_id, plan_id)
    return {**plan, "materials": list_plan_materials(owner_id, plan_id)}


def create_plan(owner_id: str, title: str, model_id: str | None = None) -> dict:
    """A new plan for the learner's selected model (`model_id`, a registered public id; 400 when
    unknown). It plans, adapts and opens its sessions with that model's work only. The model is
    fixed for the plan's life: switching the selected model later never changes the plan."""
    return study_planner_store.create_plan(owner_id, title, model_id=view_model_id(model_id))


def update_plan(owner_id: str, plan_id: str, changes: dict) -> dict:
    _require_plan(owner_id, plan_id)
    try:
        plan = study_planner_store.update_plan(owner_id, plan_id, changes)
    except study_planner_store.ActivePlanConflictError as error:
        raise PlanConflictError(str(error)) from error
    if "status" in changes:   # an archived plan's future sessions leave the calendar
        google_calendar_sync.after_planner_change(owner_id)
    return plan


def delete_plan(owner_id: str, plan_id: str) -> None:
    _require_plan(owner_id, plan_id)
    study_planner_store.delete_plan(owner_id, plan_id)
    google_calendar_sync.after_planner_change(owner_id)


# -- materials ----------------------------------------------------------------

def list_plan_materials(owner_id: str, plan_id: str) -> list[dict]:
    _require_plan(owner_id, plan_id)
    return _with_titles(owner_id, study_planner_store.list_materials(owner_id, plan_id))


def add_plan_material(owner_id: str, plan_id: str, document_id: str, deadline: str | None = None,
                      familiarity: str | None = None, goal_type: str | None = None,
                      target_date: str | None = None) -> dict:
    _require_plan(owner_id, plan_id)
    _validate_deadline(deadline)
    try:
        material = study_planner_service.add_plan_material(owner_id, plan_id, document_id, deadline, familiarity,
                                                           goal_type=goal_type, target_date=target_date)
    except ValueError as error:
        if str(error) == "Document not found.":
            raise PlanNotFoundError(str(error)) from error
        if "already part of the study plan" in str(error) or isinstance(error, study_planner_store.ActivePlanConflictError):
            raise PlanConflictError(str(error)) from error
        raise
    return _with_titles(owner_id, [material])[0]


def update_plan_material(owner_id: str, plan_id: str, material_id: str, changes: dict) -> dict:
    """`changes` holds only the fields the caller sent; an explicit None clears that field. Editing
    a goal or its dates never moves, cancels or re-plans existing sessions: the client may ask for
    an adaptation proposal afterwards, which the learner reviews before anything changes."""
    _require_material(owner_id, plan_id, material_id)
    if "deadline" in changes:
        _validate_deadline(changes["deadline"])
    material = study_planner_store.update_material(owner_id, material_id, changes)
    return _with_titles(owner_id, [material])[0]


def remove_plan_material(owner_id: str, plan_id: str, material_id: str) -> None:
    _require_material(owner_id, plan_id, material_id)
    study_planner_store.remove_material(owner_id, material_id)
    google_calendar_sync.after_planner_change(owner_id)   # its sessions were deleted with it


# -- preview ------------------------------------------------------------------

def _reason(reason) -> dict:
    return {"code": reason.code, "message": reason.message}


def _parse_local_now(local_now: str | None, offset: timedelta) -> datetime:
    """Optional NAIVE learner-local ISO datetime override. utc_offset_minutes is the only timezone
    input, so an offset-bearing value is rejected rather than silently reconciled."""
    if local_now is None:
        return (_utc_now() + offset).replace(tzinfo=None, microsecond=0)
    try:
        parsed = datetime.fromisoformat(str(local_now))
    except ValueError as error:
        raise PlanValidationError("invalid_local_now", "local_now must be an ISO datetime.",
                                  local_now=local_now) from error
    if parsed.tzinfo is not None:
        raise PlanValidationError(
            "invalid_local_now",
            "local_now must be a naive local datetime without a timezone; send the offset in utc_offset_minutes.",
            local_now=local_now,
        )
    return parsed


def check_availability_not_past(date_value: str | None, start_at: str, is_recurring: bool, utc_offset_minutes: int,
                                local_now: str | None = None) -> None:
    """A dated availability slot may not start in the learner's past (their local now comes from
    the UTC offset, as everywhere in the planner). A weekly rule has no date: it only ever applies
    from now on, so it is not checked here."""
    if is_recurring or not date_value:
        return
    now = _parse_local_now(local_now, _validate_utc_offset(utc_offset_minutes))
    try:
        start = datetime.fromisoformat(f"{date_value}T{start_at}")
    except ValueError as error:
        raise PlanValidationError("invalid_time", "start_at must be HH:MM and date YYYY-MM-DD.") from error
    if start < now.replace(second=0, microsecond=0):
        raise PlanValidationError("availability_in_past", "That time has already passed.")


def _schedule_plan(owner_id: str, plan_id: str, utc_offset_minutes: int, local_now: str | None, placements=()):
    """Shared by preview and confirm: validate the learner time context and the plan, run the
    deterministic scheduler, then apply the learner's validated placements (study_placement).
    Returns (local_now, offset, result, warnings, titles, placement) where placement is
    (entries by candidate key, applied keys, rejected placements)."""
    offset = _validate_utc_offset(utc_offset_minutes)
    local_now = _parse_local_now(local_now, offset)
    materials = study_planner_store.list_materials(owner_id, plan_id)
    if not materials:
        raise PlanValidationError("no_materials", "Add at least one document to the plan before previewing.")
    # Strictly before the learner's local date; a deadline of "today" passes validation and the
    # scheduler/capacity report decides what can still fit.
    past = [m for m in materials if m["deadline"] and date.fromisoformat(m["deadline"]) < local_now.date()]
    if past:
        titles = _document_titles(owner_id)
        raise PlanValidationError(
            "deadline_passed",
            "Some deadlines have already passed. Update or clear them, then preview again.",
            local_date=local_now.date().isoformat(),
            documents=[{"material_id": m["material_id"], "document_id": m["document_id"],
                        "document_title": titles.get(m["document_id"]), "deadline": m["deadline"]} for m in past],
        )

    availability, calendar_warnings = _effective_availability(owner_id, local_now, offset)
    context = _scheduling_context(owner_id, plan_id, now=local_now, utc_offset=offset,
                                                             availability=availability)
    # The learner's Study Preferences (daily target, break, durations) shape the plan.
    result, entries, applied, rejected = study_placement.apply_placements(
        plan_schedule(context, study_preferences.scheduler_config(owner_id)), list(placements), now=local_now,
        availability=context.availability,
        busy=context.busy_sessions, deadlines={m.document_id: m.deadline for m in context.materials},
    )

    titles = {material.document_id: material.state.title for material in context.materials}
    warnings = []
    if not any(not slot.get("busy") for slot in context.availability):
        warnings.append({"code": "no_availability"})
    for material in materials:
        if material["document_id"] not in titles:
            warnings.append({"code": "document_missing", "document_id": material["document_id"]})
    warnings.extend(calendar_warnings)
    # Not enough time before a deadline: say which material, what is missing and how much.
    for risk in deadline_risks(result):
        warnings.append({"code": "deadline_at_risk", "document_title": titles.get(risk["document_id"]), **risk})
    return local_now, offset, result, warnings, titles, (entries, applied, rejected)


def _candidate_keys(result, entries: dict) -> tuple[list[str], list[str]]:
    """The candidate key of every proposal and every unscheduled activity of a placed result."""
    by_slot = {(e.document_id, e.activity_type, e.start): key for key, e in entries.items() if e.start}
    waiting = [key for key, e in entries.items() if not e.start]
    return ([by_slot[(p.document_id, p.activity_type, p.scheduled_start)] for p in result.proposals], waiting)


def _capacity(capacity, titles: dict, keys: list[str] | None = None) -> dict:
    return {
        "status": capacity.status,
        "required_minutes": capacity.required_minutes,
        "scheduled_minutes": capacity.scheduled_minutes,
        "schedulable_minutes": capacity.schedulable_minutes,
        "available_minutes": capacity.available_minutes,
        "shortfall_minutes": capacity.shortfall_minutes,
        "unscheduled": [
            {
                "document_id": c.document_id, "document_title": titles.get(c.document_id),
                "activity_type": c.activity_type, "estimated_minutes": c.estimated_minutes,
                "deadline": c.deadline, "reason": _reason(c.reason), "artifact_id": c.artifact_id,
                "steps": [dict(step) for step in c.steps],
                **({"candidate_key": keys[index]} if keys else {}),
            }
            for index, c in enumerate(capacity.unscheduled)
        ],
    }


def _saved_session(session: dict, titles: dict) -> dict:
    """A persisted study session for the UI (reason code + its label; never the priority score).
    A combined session lists its two `steps` with their progress; `current_step` is the index of the
    first step not done yet (None when done, or for a single-activity session, whose steps are [])."""
    code = session["reason"]
    steps = session.get("steps") or []
    return {
        "session_id": session["session_id"], "document_id": session["document_id"],
        "document_title": titles.get(session["document_id"]), "activity_type": session["activity_type"],
        "scheduled_start": session["scheduled_start"], "scheduled_end": session["scheduled_end"],
        "duration_minutes": session["duration_minutes"], "status": session["status"],
        "reason": {"code": code, "message": REASON_LABELS.get(code, "")} if code else None,
        "artifact_id": session["artifact_id"], "started_at": session["started_at"],
        "completed_at": session["completed_at"], "rescheduled_from": session["rescheduled_from"],
        "manual_edit": bool(session.get("manual_edit")),
        "steps": steps, "current_step": study_combined_sessions.current_step_index(steps),
    }


def preview_plan(owner_id: str, plan_id: str, utc_offset_minutes: int, local_now: str | None = None,
                 placements=()) -> dict:
    """Run the deterministic scheduler for one plan WITHOUT saving anything.

    The learner's timezone comes only from `utc_offset_minutes` (required, a real civil offset).
    `local_now` is an optional naive local wall-clock override (deterministic/tests); when omitted,
    planner-local now is the current UTC instant shifted by that offset -- never the server's
    timezone. Insufficient capacity is a normal result (status "at_risk"); a deadline already past
    on the learner's local date is a validation error (PlanValidationError "deadline_passed").
    Each session / unscheduled activity carries its `candidate_key`; `placements` (the learner's
    moves, see study_placement) are applied when valid and listed under placements.rejected if not.
    """
    _require_plan(owner_id, plan_id)
    local_now, offset, result, warnings, titles, (entries, applied, rejected) = _schedule_plan(
        owner_id, plan_id, utc_offset_minutes, local_now, placements)
    session_keys, waiting_keys = _candidate_keys(result, entries)
    return {
        "plan_id": plan_id,
        "persisted": False,
        "local_now": local_now.isoformat(),
        "utc_offset_minutes": int(offset.total_seconds() // 60),
        "sessions": [
            {
                "document_id": p.document_id, "document_title": titles.get(p.document_id),
                "activity_type": p.activity_type, "scheduled_start": p.scheduled_start,
                "scheduled_end": p.scheduled_end, "duration_minutes": p.duration_minutes,
                "reason": _reason(p.reason), "artifact_id": p.artifact_id,
                "steps": [dict(step) for step in p.steps],
                "candidate_key": key, "placed": key in applied,
            }
            for p, key in zip(result.proposals, session_keys)
        ],
        "capacity": _capacity(result.capacity, titles, waiting_keys),
        "placements": {"applied": sorted(applied), "rejected": rejected},
        "warnings": warnings,
    }


def confirm_plan(owner_id: str, plan_id: str, utc_offset_minutes: int, local_now: str | None = None,
                 placements=()) -> dict:
    """Recompute the schedule server-side (the client never sends sessions) and save it: every
    proposed session plus one schedule_run, atomically. A partial (at_risk) plan may be confirmed
    as long as something can be scheduled; a plan that already has active sessions is a conflict.
    The learner's placements are re-validated against this recomputation: if any is stale or
    invalid the whole confirm is refused (409 placement_rejected) and nothing is saved."""
    _require_plan(owner_id, plan_id)
    if study_planner_store.count_active_plan_sessions(owner_id, plan_id):
        raise PlanConflictError("This plan is already confirmed.")
    local_now, offset, result, warnings, titles, (_, _, rejected) = _schedule_plan(
        owner_id, plan_id, utc_offset_minutes, local_now, placements)
    if rejected:
        raise SessionConflictError("placement_rejected", rejected[0]["message"], placements=rejected)
    if not result.proposals:
        raise PlanValidationError(
            "nothing_to_schedule",
            "Nothing can be scheduled with the current availability and deadlines.",
            capacity=_capacity(result.capacity, titles),
        )
    records = [p.to_session_record() for p in result.proposals]
    _require_new_session_lengths(records)
    try:
        saved = study_planner_store.confirm_plan_sessions(owner_id, plan_id, records, reason="confirm")
    except study_planner_store.PlanAlreadyConfirmedError as error:
        raise PlanConflictError("This plan is already confirmed.") from error
    except study_planner_store.ScheduleOverlapError as error:
        raise SessionConflictError("schedule_overlap", str(error)) from error
    return _with_calendar_sync(owner_id, {
        "plan_id": plan_id,
        "persisted": True,
        "schedule_run_id": saved["schedule_run"]["schedule_run_id"],
        "local_now": local_now.isoformat(),
        "utc_offset_minutes": int(offset.total_seconds() // 60),
        "sessions": [_saved_session(session, titles) for session in saved["sessions"]],
        "capacity": _capacity(result.capacity, titles),
        "warnings": warnings,
    }, int(offset.total_seconds() // 60))


def _require_new_session_lengths(records) -> None:
    """Every session about to be CREATED lasts at least the minimum (moves and existing sessions are
    never re-checked). The scheduler already guarantees this; a violation is refused, never resized."""
    for record in records:
        try:
            validate_new_session_minutes(record["duration_minutes"])
        except SessionDurationError as error:
            raise PlanValidationError(SessionDurationError.code, str(error),
                                      activity_type=record.get("activity_type"),
                                      duration_minutes=record["duration_minutes"]) from error


class SessionConflictError(Exception):
    """A lifecycle action the session cannot take in its current state (HTTP 409, machine-readable payload)."""

    def __init__(self, code: str, message: str, **details):
        super().__init__(message)
        self.payload = {"code": code, "message": message, **details}


# Which study tool each activity opens. review is resolved from the document's state.
ACTIVITY_TOOLS = {"summary": "summary", "flashcards": "flashcards", "quiz": "quiz", "quiz_retry": "quiz",
                  "written_quiz": "quiz"}


def _session_tool(owner_id: str, session: dict, model_id: str | None) -> tuple[str, bool, str | None]:
    """(tool, artifact_available, prerequisite) for a session. review prefers the flashcards
    (a review of the key points), then the summary, then a quiz the learner already has; with
    none of them it opens Flashcards, whose empty state offers to create the set.

    A quiz session without any quiz yet opens the Quiz tab's unified Create Quiz flow; a new quiz is
    built from the document's flashcards, so without them prerequisite="flashcards" (the Create Quiz
    sheet then says "Create Flashcards first" and links to the Flashcards tab). Nothing is generated
    here. What exists is `model_id`'s work only (the model the session opens with)."""
    state = get_document_study_state(owner_id, session["document_id"], model_id=model_id)
    has_summary = bool(state and state.summary.available)
    has_cards = bool(state and state.flashcards.available and state.flashcards.card_count)
    has_quiz = bool(state and state.quiz.quiz_count)
    activity = session["activity_type"]
    if activity == "review":
        if has_cards:
            return "flashcards", True, None
        if has_summary:
            return "summary", True, None
        if has_quiz:
            return "quiz", True, None
        return "flashcards", False, None
    tool = ACTIVITY_TOOLS[activity]
    available = {"summary": has_summary, "flashcards": has_cards, "quiz": has_quiz}[tool]
    prerequisite = "flashcards" if tool == "quiz" and not available and not has_cards else None
    return tool, available, prerequisite


def _plan_model(owner_id: str, plan_id: str) -> str | None:
    """The plan's model (None: a plan created before plans had a model)."""
    return (study_planner_store.get_plan(owner_id, plan_id) or {}).get("model_id")


def _scheduling_context(owner_id: str, plan_id: str, **options):
    """The plan's scheduling context. A plan without a model (older) is never planned or adapted:
    HTTP 400 plan_model_required, nothing changed; its sessions are kept and stay usable."""
    try:
        return study_planner_service.build_scheduling_context(owner_id, plan_id, **options)
    except study_planner_service.PlanModelRequiredError as error:
        raise PlanValidationError("plan_model_required", str(error), plan_id=plan_id) from error


def _model_offered(model_id: str) -> bool:
    """Whether this deployment can work with `model_id` now (an allowed, enabled generation model)."""
    try:
        resolve_generation_model(model_id)
    except ValueError:
        return False
    return True


def _written_quiz_artifact(owner_id: str, session: dict) -> str | None:
    """The flashcard practice quiz an earlier written_quiz session already created (its quiz_id),
    so it keeps opening that same quiz with its saved answers and score; None otherwise. The planner
    no longer creates written (short answer) quizzes: such a session without one practices the
    flashcards instead."""
    if session.get("artifact_id"):
        quiz = get_quiz_by_id(session["artifact_id"], owner_id)
        if is_flashcard_quiz(quiz) and quiz.get("document_id") == session["document_id"]:
            return quiz["quiz_id"]
    return None


def _transition(owner_id: str, session_id: str, action: str) -> tuple[dict, bool]:
    try:
        return study_planner_store.transition_session(owner_id, session_id, action)
    except study_planner_store.SessionTransitionError as error:
        raise SessionConflictError(error.code, str(error), status=error.status) from error
    except ValueError as error:
        raise PlanNotFoundError(str(error)) from error


def _current_step_session(session: dict) -> tuple[dict, int | None]:
    """(the session as its current step, that step's index). A combined session opens the tool of
    its first step not done yet (the last one once both are done); a single session is itself."""
    steps = session.get("steps") or []
    if not steps:
        return session, None
    index = study_combined_sessions.current_step_index(steps)
    index = len(steps) - 1 if index is None else index
    step = steps[index]
    artifact = step.get("artifact_id")
    # The row's artifact_id is the quiz's when it existed at planning time, else the other step's (a
    # flashcard set or summary) -- never use that one as the quiz step's quiz.
    if (not artifact and step["activity_type"] in ("quiz", "quiz_retry")
            and session["artifact_id"] not in {other.get("artifact_id") for other in steps if other is not step}):
        artifact = session["artifact_id"]
    return {**session, "activity_type": step["activity_type"], "artifact_id": artifact}, index


def start_session(owner_id: str, session_id: str, utc_offset_minutes: int, local_now: str | None = None,
                  selected_model_id: str | None = None) -> dict:
    """Start (or resume) one session and say which tool to open for it. A scheduled session whose
    time is over on the learner's clock (scheduled_end <= local now -- the same boundary the page
    uses for "Session not completed") is missed: it can be rescheduled or skipped, not started.
    Resuming an in-progress session is unaffected. A combined session opens the existing tool of its
    current step (`current_step`); nothing is ever generated here.

    The session opens with its plan's model. When this deployment does not offer that model the
    session is NOT started (409 model_unavailable): it never silently opens with another model. A
    plan without a model (older) opens with `selected_model_id` (else the default model)."""
    now = _parse_local_now(local_now, _validate_utc_offset(utc_offset_minutes))
    selected_model_id = view_model_id(selected_model_id)
    current = study_planner_store.get_session(owner_id, session_id)
    if current and current["status"] == "scheduled" and current["scheduled_end"] <= now.isoformat():
        raise SessionConflictError("session_missed", "This session's time has passed. Reschedule it instead.",
                                   status=current["status"])
    plan_model = _plan_model(owner_id, current["plan_id"]) if current else None
    if plan_model and not _model_offered(plan_model):
        raise SessionConflictError(
            "model_unavailable",
            f"This plan uses {generation_model_label(plan_model)}, which is not available right now. "
            "The session was not started.", model_id=plan_model, status=current["status"])
    tool_model = plan_model or selected_model_id or DEFAULT_GENERATION_MODEL
    session, started = _transition(owner_id, session_id, "start")
    prerequisite = None
    current, step_index = _current_step_session(session)
    if current["activity_type"] == "written_quiz":
        # An older session: its saved practice quiz, else recall practice in Flashcards.
        if _written_quiz_artifact(owner_id, current):
            tool, artifact_available = "quiz", True
        else:
            tool, artifact_available, _ = _session_tool(owner_id, {**current, "activity_type": "flashcards"}, tool_model)
    else:
        tool, artifact_available, prerequisite = _session_tool(owner_id, current, tool_model)
    # The client opens the session with the plan's model (None: keep the selected one -- an older plan).
    return _with_calendar_sync(owner_id, {"session": _saved_session(session, _document_titles(owner_id)), "started": started,
                                          "model_id": _plan_model(owner_id, session["plan_id"]),
                                          "tool": tool, "artifact_available": artifact_available,
                                          "prerequisite": prerequisite, "current_step": step_index,
                                          "step_activity_type": current["activity_type"] if step_index is not None else None,
                                          "step_artifact_id": current["artifact_id"] if step_index is not None else None},
                               utc_offset_minutes)


def complete_session_step(owner_id: str, session_id: str, step_index: int) -> dict:
    """Mark the current step of an in-progress combined session done; the last step completes the
    session itself. Repeating it is a no-op. Steps must be done in order."""
    try:
        session, changed = study_planner_store.complete_session_step(owner_id, session_id, step_index)
    except study_planner_store.SessionTransitionError as error:
        raise SessionConflictError(error.code, str(error), status=error.status) from error
    except ValueError as error:
        raise PlanNotFoundError(str(error)) from error
    return _with_calendar_sync(owner_id, {"session": _saved_session(session, _document_titles(owner_id)), "changed": changed,
                                          "session_completed": session["status"] == "completed"})


def complete_session(owner_id: str, session_id: str) -> dict:
    """in_progress -> completed (completed_at stamped once); completing again is a no-op."""
    session, changed = _transition(owner_id, session_id, "complete")
    # A completed session keeps its Google event (nothing to write unless it was never synced).
    return _with_calendar_sync(owner_id, {"session": _saved_session(session, _document_titles(owner_id)), "changed": changed})


def complete_quiz_from_attempt(owner_id: str, document_id: str, attempt: dict, *, session_id: str | None = None,
                               practice: bool = False) -> dict | None:
    """After a quiz attempt is graded and saved, complete the quiz part of the planned session it was
    taken for (study_planner_store.complete_quiz_activity: a single quiz session, or the quiz step of
    a combined session). The session is the one the Quiz Player names (`session_id`, from Start);
    without one, only a started session that planned exactly this quiz is used, and only when it is
    the only such session. Returns None when no session applies, else {"status": "completed" |
    "unchanged" | "not_applied", ...}; it never raises, because the attempt itself is already saved."""
    if not attempt.get("completed") or not attempt.get("quiz_id") or not attempt.get("attempt_id"):
        return None
    if not session_id:
        candidates = study_planner_store.in_progress_quiz_sessions(owner_id, document_id, attempt["quiz_id"])
        if len(candidates) != 1:
            return None
        session_id = candidates[0]
    # A session of a plan with a model is completed only by a quiz that model generated: another
    # model's (or an unknown-model) quiz never completes it. Both models are fixed once recorded.
    planned = study_planner_store.get_session(owner_id, session_id)
    plan_model = _plan_model(owner_id, planned["plan_id"]) if planned else None
    if plan_model and get_quiz_models([attempt["quiz_id"]], owner_id).get(attempt["quiz_id"]) != plan_model:
        return {"status": "not_applied", "session_id": session_id, "code": "quiz_model_mismatch",
                "message": f"This quiz was not made with {generation_model_label(plan_model)}, the model of this study plan."}
    try:
        session, changed, step_index = study_planner_store.complete_quiz_activity(
            owner_id, session_id, document_id=document_id, quiz_id=attempt["quiz_id"],
            attempt_id=attempt["attempt_id"], practice=practice)
    except study_planner_store.SessionTransitionError as error:
        return {"status": "not_applied", "session_id": session_id, "code": error.code, "message": str(error)}
    except ValueError:
        return {"status": "not_applied", "session_id": session_id, "code": "session_not_found",
                "message": "Study session not found."}
    response = {"status": "completed" if changed else "unchanged", "session_id": session_id, "changed": changed,
                "session": _saved_session(session, _document_titles(owner_id)), "step_index": step_index,
                "session_completed": session["status"] == "completed"}
    # Same Google Calendar handling as a manual Complete: a completed session keeps its event.
    return _with_calendar_sync(owner_id, response) if changed else response


def skip_session(owner_id: str, session_id: str) -> dict:
    """scheduled/in_progress -> skipped. The row is kept as history; skipping again is a no-op."""
    session, changed = _transition(owner_id, session_id, "skip")
    # A skipped session's Google event is deleted.
    return _with_calendar_sync(owner_id, {"session": _saved_session(session, _document_titles(owner_id)), "changed": changed})


def reschedule_session(owner_id: str, session_id: str, utc_offset_minutes: int, local_now: str | None = None,
                       target_start: str | None = None, duration_minutes: int | None = None) -> dict:
    """Move one session to the first usable slot: inside the learner's availability, clear of busy
    sessions, from now (or, for a session still ahead, after its current end) up to the material's
    deadline. Only when nothing fits by the deadline -- or the deadline has already passed -- is a
    slot after it used (after_deadline=true), within the default planning horizon. Nothing else in
    the plan moves.

    With `target_start` (a calendar drag or the Edit form) the session moves to exactly that start
    instead, when the window is valid (study_placement.validate_window); otherwise 409 with the reason
    and no write. `duration_minutes` (Edit form) also sets a new length. Both are the learner's own
    choice: the new session is marked manual_edit, so Auto Plan / adaptation never change it."""
    session = study_planner_store.get_session(owner_id, session_id)
    if not session:
        raise PlanNotFoundError("Study session not found.")
    offset = _validate_utc_offset(utc_offset_minutes)
    now = _parse_local_now(local_now, offset)
    material = study_planner_store.get_plan_material(owner_id, session["plan_id"], session["document_id"])
    availability, _ = _effective_availability(owner_id, now, offset)
    if duration_minutes is not None:
        try:
            validate_new_session_minutes(duration_minutes)
        except SessionDurationError as error:
            raise SessionConflictError(SessionDurationError.code, str(error), status=session["status"]) from error
        if duration_minutes > study_preferences.MAX_SESSION_MINUTES:
            raise SessionConflictError("session_too_long", f"A study session can last at most "
                                       f"{study_preferences.MAX_SESSION_MINUTES} minutes.", status=session["status"])
        target_start = target_start or session["scheduled_start"]
    if target_start is not None:
        return _with_calendar_sync(owner_id, _reschedule_to(owner_id, session, target_start, now,
                                                            material["deadline"] if material else None, availability,
                                                            duration_minutes),
                                   utc_offset_minutes)
    config = study_preferences.scheduler_config(owner_id)
    deadline = date.fromisoformat(material["deadline"]) if material and material["deadline"] else None
    context = SchedulingContext(
        owner_id=owner_id, plan_id=session["plan_id"], now=now, utc_offset=offset, materials=(),
        availability=tuple(availability),
        busy_sessions=tuple(s for s in study_planner_store.list_busy_sessions(owner_id, start_from=now.date().isoformat())
                            if s["session_id"] != session_id),
    )
    scheduled_end = datetime.fromisoformat(session["scheduled_end"])
    earliest = scheduled_end if scheduled_end > now else None
    horizon = now.date() + timedelta(days=DEFAULT_CONFIG.default_horizon_days)
    slot, after_deadline = None, False
    if deadline is None or deadline >= now.date():
        slot = find_next_slot(context, session["duration_minutes"], deadline or horizon, earliest, config)
    if slot is None and deadline is not None:
        slot = find_next_slot(context, session["duration_minutes"], max(horizon, deadline), earliest, config)
        after_deadline = slot is not None
    if slot is None:
        raise SessionConflictError(
            "no_available_slot",
            "No free study time is left" + (" before the deadline" if deadline else "")
            + ". Add availability, then try again.", status=session["status"])
    try:
        previous, moved = study_planner_store.reschedule_session(owner_id, session_id, *slot)
    except study_planner_store.SessionTransitionError as error:
        raise SessionConflictError(error.code, str(error), status=error.status) from error
    titles = _document_titles(owner_id)
    # The Google event of the original session moves with it (updated in place, not duplicated).
    return _with_calendar_sync(owner_id, {"session": _saved_session(moved, titles), "previous": _saved_session(previous, titles),
                                          "after_deadline": after_deadline}, utc_offset_minutes)


def _reschedule_to(owner_id: str, session: dict, target_start: str, now: datetime, deadline: str | None,
                   availability: list[dict], duration_minutes: int | None = None) -> dict:
    if session["status"] not in study_planner_store.RESCHEDULABLE_STATUSES:
        raise SessionConflictError("session_not_reschedulable", f"A {session['status']} session cannot be rescheduled.",
                                   status=session["status"])
    busy = [s for s in study_planner_store.list_busy_sessions(owner_id, start_from=now.date().isoformat())
            if s["session_id"] != session["session_id"]]
    try:
        start, end = study_placement.validate_window(
            target_start, duration_minutes or session["duration_minutes"], now=now,
            availability=availability, deadline=deadline, busy=busy)
    except study_placement.PlacementError as error:
        raise SessionConflictError(error.code, str(error), status=session["status"]) from error
    try:
        # One transaction; the store re-checks status and overlap and keeps the rescheduled_from lineage.
        previous, moved = study_planner_store.reschedule_session(owner_id, session["session_id"], start, end,
                                                                 duration_minutes=duration_minutes, manual=True)
    except study_planner_store.SessionTransitionError as error:
        raise SessionConflictError(error.code, str(error), status=error.status) from error
    titles = _document_titles(owner_id)
    return {"session": _saved_session(moved, titles), "previous": _saved_session(previous, titles),
            "after_deadline": False}


def _live_context(owner_id: str, plan_id: str, utc_offset_minutes: int, local_now: str | None):
    plan = _require_plan(owner_id, plan_id)
    if plan["status"] != "active":
        raise PlanValidationError("plan_not_active", "Only an active plan can take new sessions.")
    offset = _validate_utc_offset(utc_offset_minutes)
    now = _parse_local_now(local_now, offset)
    availability, _ = _effective_availability(owner_id, now, offset)
    # A plan without a model (older) is never adapted: 400 plan_model_required, nothing written.
    context = _scheduling_context(owner_id, plan_id, now=now, utc_offset=offset, availability=availability)
    return now, context, study_planner_store.list_sessions(owner_id, plan_id=plan_id)


def list_live_candidates(owner_id: str, plan_id: str, utc_offset_minutes: int, local_now: str | None = None) -> list[dict]:
    """Activities the scheduler still wants for a confirmed plan that no scheduled / in-progress
    session covers -- the only things a learner may drag onto the calendar. Read-only."""
    now, context, plan_sessions = _live_context(owner_id, plan_id, utc_offset_minutes, local_now)
    config = study_preferences.scheduler_config(owner_id)
    busy = study_planner_store.list_busy_sessions(owner_id, start_from=now.date().isoformat())
    found = []
    for item in study_placement.live_candidates(context, plan_sessions, config):
        candidate = item["candidate"]
        found.append({"candidate_key": item["candidate_key"], "document_id": candidate.document_id,
                      "document_title": item["title"], "activity_type": candidate.activity_type,
                      "estimated_minutes": candidate.estimated_minutes, "deadline": candidate.deadline,
                      "reason": _reason(candidate.reason), "artifact_id": candidate.artifact_id,
                      "steps": [dict(step) for step in candidate.steps],
                      # Why it has no session yet (pacing vs. genuinely no room), for the Study Queue.
                      "queue_reason": study_placement.queue_reason(
                          candidate.estimated_minutes, candidate.deadline, now=now, availability=context.availability,
                          busy=busy, horizon_days=config.default_horizon_days)})
    return found


def place_live_candidate(owner_id: str, plan_id: str, key: str, target_start: str, utc_offset_minutes: int,
                         local_now: str | None = None) -> dict:
    """Schedule one still-wanted activity (by candidate_key, recomputed here) at the learner's chosen
    start. Validated like any placement, then written atomically: if the plan's sessions changed
    since they were read, nothing is saved (409 stale_plan)."""
    now, context, plan_sessions = _live_context(owner_id, plan_id, utc_offset_minutes, local_now)
    match = next((item for item in study_placement.live_candidates(context, plan_sessions,
                                                                   study_preferences.scheduler_config(owner_id))
                  if item["candidate_key"] == key), None)
    if match is None:
        raise SessionConflictError("candidate_stale", study_placement.PLACEMENT_MESSAGES["candidate_stale"], status="")
    candidate = match["candidate"]
    try:
        start, end = study_placement.validate_window(
            target_start, candidate.estimated_minutes, now=now, availability=context.availability,
            deadline=candidate.deadline,
            busy=study_planner_store.list_busy_sessions(owner_id, start_from=now.date().isoformat()))
    except study_placement.PlacementError as error:
        raise SessionConflictError(error.code, str(error), status="") from error
    record = {"document_id": candidate.document_id, "activity_type": candidate.activity_type,
              "scheduled_start": start, "scheduled_end": end, "duration_minutes": candidate.estimated_minutes,
              "reason": candidate.reason.code, "artifact_id": candidate.artifact_id}
    if candidate.steps:
        record["steps"] = [dict(step) for step in candidate.steps]
    _require_new_session_lengths([record])
    try:
        written = study_planner_store.apply_adaptation_changes(
            owner_id, plan_id, study_planner_store.plan_sessions_fingerprint(plan_sessions), now.isoformat(),
            added=[record], moved=[], cancelled=[], replaced=[])
    except study_planner_store.SessionTransitionError as error:
        raise SessionConflictError(error.code, str(error), status=error.status) from error
    session = study_planner_store.get_session(owner_id, written["added"][0])
    return _with_calendar_sync(owner_id, {"session": _saved_session(session, _document_titles(owner_id))},
                               utc_offset_minutes)


def _compute_adaptation(owner_id: str, plan_id: str, trigger: dict, utc_offset_minutes: int,
                        local_now: str | None):
    """(result, local now, the plan sessions it was computed from) -- persisted state only."""
    plan = _require_plan(owner_id, plan_id)
    if plan["status"] != "active":
        raise PlanValidationError("plan_not_active", "Only an active plan can be adapted.")
    offset = _validate_utc_offset(utc_offset_minutes)
    now = _parse_local_now(local_now, offset)
    try:
        parsed = study_adaptation.AdaptationTrigger(**trigger)
    except (TypeError, ValueError) as error:
        raise PlanValidationError("invalid_trigger", str(error)) from error
    availability, _ = _effective_availability(owner_id, now, offset)
    # A plan without a model (older) is never adapted: 400 plan_model_required, nothing written.
    context = _scheduling_context(owner_id, plan_id, now=now, utc_offset=offset, availability=availability)
    plan_sessions = study_planner_store.list_sessions(owner_id, plan_id=plan_id)
    # Exact plan isolation: a trigger may only name this plan's own documents and sessions.
    if parsed.document_id and parsed.document_id not in {m.document_id for m in context.materials}:
        raise PlanNotFoundError("That document is not part of this study plan.")
    if parsed.session_id and parsed.session_id not in {s["session_id"] for s in plan_sessions}:
        raise PlanNotFoundError("That session is not part of this study plan.")
    if parsed.kind == "quiz_completed":
        # Quiz-driven adaptation needs the quiz itself, attributed to this plan's model: without a
        # quiz_id the result could be any model's, so it is refused (400), nothing changed.
        if not parsed.quiz_id:
            raise PlanValidationError("invalid_trigger", "quiz_completed needs the completed quiz's quiz_id.")
        quiz = get_quiz_by_id(parsed.quiz_id, owner_id)
        if not quiz or quiz.get("document_id") != parsed.document_id or quiz.get("model_id") != plan["model_id"]:
            # Another model's (or an unknown-model) quiz: this plan does not adapt to it.
            label = generation_model_label(plan["model_id"])
            return study_adaptation.AdaptationResult(
                trigger=parsed, added=(), moved=(), cancelled=(), unchanged_count=len(plan_sessions), warnings=(),
                significance="small",
                reasons=(f"This quiz was not made with {label}, the model of this study plan, so the plan is unchanged.",),
            ), now, plan_sessions
    try:
        result = study_adaptation.propose_adaptation(study_adaptation.AdaptationContext(
            trigger=parsed, now=now, utc_offset=offset, materials=context.materials,
            plan_sessions=tuple(plan_sessions), availability=context.availability,
            busy_sessions=context.busy_sessions,
        ), study_adaptation.AdaptationConfig(scheduler=study_preferences.scheduler_config(owner_id)))
    except ValueError as error:
        raise PlanValidationError("invalid_trigger", str(error)) from error
    return result, now, plan_sessions


def propose_adaptation(owner_id: str, plan_id: str, trigger: dict, utc_offset_minutes: int,
                       local_now: str | None = None) -> dict:
    """Read-only adaptive replanning proposal for one active plan (Phase 5A): what should change in
    its future sessions after `trigger`. Reads persisted state only and never writes."""
    result, now, _ = _compute_adaptation(owner_id, plan_id, trigger, utc_offset_minutes, local_now)
    return {"plan_id": plan_id, "persisted": False, "local_now": now.isoformat(), **result.to_dict()}


def apply_adaptation(owner_id: str, plan_id: str, trigger: dict, utc_offset_minutes: int,
                     local_now: str | None = None, confirm: bool = False) -> dict:
    """Recompute the proposal for `trigger` server-side (the client never sends changes) and apply
    it atomically. A large proposal, and any follow-up suggested after a quiz (Preview -> Confirm),
    is only applied with confirm=true; otherwise -- and when there is nothing to change -- it is
    returned with applied=false and nothing is written."""
    result, now, plan_sessions = _compute_adaptation(owner_id, plan_id, trigger, utc_offset_minutes, local_now)
    proposal = result.to_dict()
    base = {"plan_id": plan_id, "local_now": now.isoformat(), **proposal}
    if not result.change_count:
        return {**base, "applied": False, "requires_confirmation": False, "sessions": []}
    if (result.significance == "large" or result.trigger.kind == "quiz_completed") and not confirm:
        return {**base, "applied": False, "requires_confirmation": True, "sessions": []}
    by_id = {s["session_id"]: s for s in plan_sessions}
    added = [{"document_id": a.document_id, "activity_type": a.activity_type, "scheduled_start": a.scheduled_start,
              "scheduled_end": a.scheduled_end, "duration_minutes": a.duration_minutes, "reason": a.reason_code,
              "artifact_id": a.artifact_id, "rescheduled_from": a.replaces_session_id,
              **({"steps": [dict(step) for step in a.steps]} if a.steps else {})} for a in result.added]
    _require_new_session_lengths(added)
    replaced = sorted({a.replaces_session_id for a in result.added if a.replaces_session_id
                       and by_id[a.replaces_session_id]["status"] in ("scheduled", "missed")})
    try:
        written = study_planner_store.apply_adaptation_changes(
            owner_id, plan_id, study_planner_store.plan_sessions_fingerprint(plan_sessions), now.isoformat(),
            added=added, moved=[(m.session_id, m.to_start, m.to_end) for m in result.moved],
            cancelled=[c.session_id for c in result.cancelled], replaced=replaced,
        )
    except study_planner_store.SessionTransitionError as error:
        raise SessionConflictError(error.code, str(error), status=error.status) from error
    for row, new_id in zip(proposal["added"], written["added"]):
        row["session_id"] = new_id
    for row in proposal["moved"]:
        row["new_session_id"] = written["moved"][row["session_id"]]
    affected = (written["added"] + [m.session_id for m in result.moved] + list(written["moved"].values())
                + [c.session_id for c in result.cancelled] + replaced)
    titles = _document_titles(owner_id)
    refreshed = sorted((study_planner_store.get_session(owner_id, session_id) for session_id in affected),
                       key=lambda s: (s["scheduled_start"], s["session_id"]))
    return _with_calendar_sync(owner_id, {**base, **proposal, "applied": True, "requires_confirmation": False,
                                          "sessions": [_saved_session(s, titles) for s in refreshed]}, utc_offset_minutes)


def document_progress(owner_id: str, document_id: str, utc_offset_minutes: int, local_now: str | None = None,
                      model_id: str | None = None) -> dict:
    """Read-only learner progress for one owned document (Phase 6A); `model_id`'s work only when given."""
    model_id = view_model_id(model_id)
    now = _parse_local_now(local_now, _validate_utc_offset(utc_offset_minutes))
    progress = study_progress.document_progress(owner_id, document_id, now, model_id)
    if progress is None:
        raise PlanNotFoundError("Document not found.")
    return progress


def document_progress_many(owner_id: str, document_ids: list[str], utc_offset_minutes: int,
                           local_now: str | None = None, model_id: str | None = None) -> dict[str, dict]:
    """document_progress for several owned documents in one call (Home lists every document).

    Documents that are not found (deleted meanwhile, or not owned) are simply left out.
    """
    model_id = view_model_id(model_id)
    now = _parse_local_now(local_now, _validate_utc_offset(utc_offset_minutes))
    result = {}
    for document_id in dict.fromkeys(document_ids):   # de-duplicated, order kept
        progress = study_progress.document_progress(owner_id, document_id, now, model_id)
        if progress is not None:
            result[document_id] = progress
    return result


def plan_progress(owner_id: str, plan_id: str, utc_offset_minutes: int, local_now: str | None = None,
                  model_id: str | None = None) -> dict:
    """Read-only aggregate progress for one owned plan (Phase 6A): the plan's model's; `model_id`
    (the learner's selected model) only for a plan without one."""
    now = _parse_local_now(local_now, _validate_utc_offset(utc_offset_minutes))
    progress = study_progress.plan_progress(owner_id, plan_id, now, view_model_id(model_id))
    if progress is None:
        raise PlanNotFoundError("Study plan not found.")
    return progress


def list_plan_sessions(owner_id: str, plan_id: str) -> list[dict]:
    """The plan's persisted sessions (the confirmed weekly plan), in time order."""
    _require_plan(owner_id, plan_id)
    titles = _document_titles(owner_id)
    return [_saved_session(s, titles) for s in study_planner_store.list_sessions(owner_id, plan_id=plan_id)]
