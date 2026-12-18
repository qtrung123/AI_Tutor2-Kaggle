"""Deterministic adaptive replanning for Study Planner v2 (Phase 5A): PROPOSALS ONLY.

Given what just happened (a trigger) and the persisted plan, propose the smallest set of changes
to the plan's FUTURE sessions. Nothing is written here: the result lists sessions to add, move or
cancel, how many stay unchanged, warnings, human-readable reasons and a small|large significance.

Rules
- Only future sessions (status 'scheduled', starting at/after now) of the affected documents can
  change. Completed / in-progress / skipped / missed / rescheduled rows and anything already
  under way are history: they are never touched and they keep occupying their time.
- A completed quiz only ever ADDS (study_scheduler.after_quiz_followups): below 60% one Review and
  one Quiz Retry, minus any review / retry already planned after the quiz, the Review first; at or
  above 60% nothing changes. No session is moved or cancelled because of a score, and when a
  follow-up does not fit the proposal says so instead of rearranging the plan. Its proposal always
  waits for the learner to confirm it (study_plan_api_service.apply_adaptation).
- For the other triggers the steps a document still needs come from the scheduler itself
  (study_scheduler._build_steps). Existing sessions are matched to those steps first; only what no
  longer fits is moved, only what is missing is added, and only what is truly obsolete is cancelled.
- New/moved sessions stay inside the learner's availability, never overlap busy time (padded by
  the session gap), respect the daily comfortable capacity, heavy-session limits, per-document
  daily limits and day spacing between a document's steps, and never land after a deadline: a
  step that no longer fits before it becomes a warning instead.
- Balanced like the initial plan (study_scheduler, Task 2): a session added or moved after a
  missed/skipped session or a deadline change prefers a day the document has no session on yet,
  and after a deadline change the document's remaining new-material steps are paced over
  its spread window (until the final review window, the target date, or a week for flexible learning).
  These are preferences only: when nothing fits that way, the earliest valid slot is used as before.
- A session the learner set by hand (manual_edit) is never moved, resized or cancelled here: it
  satisfies its step as it is, and when it no longer fits (availability, deadline) the proposal
  only warns about it ("manual_session_conflict").
- Deterministic: same input, same output (sorted iteration, no clock reads, no randomness).
"""

from dataclasses import dataclass, field, replace
from datetime import date, datetime, timedelta

from backend import study_combined_sessions as combined
from backend.study_session_duration import at_least_minimum
from backend.study_time import at_minute, end_minute, free_minutes_by_date, subtract_minute_interval, to_minutes
from backend.study_scheduler import (
    DEFAULT_CONFIG, SchedulerConfig, _build_steps, _Step, after_quiz_followups, is_heavy, resolve_clock, spread_end,
    target_date,
)
from backend.study_placement import planning_material
from backend.study_scheduler_contracts import REASON_FINAL_REVIEW, REASON_RESCHEDULED, MaterialContext

TRIGGER_KINDS = ("quiz_completed", "session_missed", "session_skipped", "availability_changed", "deadline_changed",
                 "materials_added")
_ACTIVITY_NAMES = {"summary": "summary", "flashcards": "flashcards", "quiz": "quiz", "review": "review",
                   "quiz_retry": "quiz retry", "written_quiz": "written quiz"}


@dataclass(frozen=True)
class AdaptationConfig:
    # small = at most this many changes, all within at most this many documents; otherwise large.
    small_max_changes: int = 2
    small_max_documents: int = 1
    scheduler: SchedulerConfig = DEFAULT_CONFIG


DEFAULT_ADAPTATION_CONFIG = AdaptationConfig()


@dataclass(frozen=True)
class AdaptationTrigger:
    kind: str
    document_id: str | None = None   # quiz_completed / deadline_changed (materials_added: optional filter)
    session_id: str | None = None    # session_missed / session_skipped
    quiz_id: str | None = None       # quiz_completed: the quiz just finished (checked against the plan's model)

    def __post_init__(self):
        if self.kind not in TRIGGER_KINDS:
            raise ValueError(f"Unknown adaptation trigger: {self.kind}.")
        if self.kind in ("quiz_completed", "deadline_changed") and not self.document_id:
            raise ValueError(f"{self.kind} needs a document_id.")
        if self.kind in ("session_missed", "session_skipped") and not self.session_id:
            raise ValueError(f"{self.kind} needs a session_id.")


@dataclass(frozen=True)
class AdaptationContext:
    """Everything a proposal may read. `now` is naive learner-local (the planner convention).
    `plan_sessions`: every session of THIS plan (any status). `busy_sessions`: the owner's sessions
    that occupy time (study_planner_store.list_busy_sessions, all plans)."""
    trigger: AdaptationTrigger
    now: datetime
    materials: tuple[MaterialContext, ...]
    plan_sessions: tuple[dict, ...]
    availability: tuple[dict, ...]
    busy_sessions: tuple[dict, ...]
    utc_offset: timedelta | None = None


@dataclass(frozen=True)
class AddedSession:
    document_id: str
    activity_type: str
    scheduled_start: str
    scheduled_end: str
    duration_minutes: int
    reason_code: str
    message: str
    artifact_id: str | None = None
    replaces_session_id: str | None = None
    steps: tuple = ()   # a combined session's two steps


@dataclass(frozen=True)
class MovedSession:
    session_id: str
    document_id: str
    activity_type: str
    from_start: str
    from_end: str
    to_start: str
    to_end: str
    message: str


@dataclass(frozen=True)
class CancelledSession:
    session_id: str
    document_id: str
    activity_type: str
    scheduled_start: str
    message: str


@dataclass(frozen=True)
class AdaptationResult:
    trigger: AdaptationTrigger
    added: tuple[AddedSession, ...]
    moved: tuple[MovedSession, ...]
    cancelled: tuple[CancelledSession, ...]
    unchanged_count: int
    warnings: tuple[dict, ...]
    significance: str   # small | large
    reasons: tuple[str, ...]

    @property
    def change_count(self) -> int:
        return len(self.added) + len(self.moved) + len(self.cancelled)

    def to_dict(self) -> dict:
        def rows(items):
            return [{key: (list(value) if key == "steps" else value) for key, value in item.__dict__.items()}
                    for item in items]
        return {
            "trigger": {key: value for key, value in self.trigger.__dict__.items() if value is not None},
            "added": rows(self.added), "moved": rows(self.moved), "cancelled": rows(self.cancelled),
            "unchanged_count": self.unchanged_count, "change_count": self.change_count,
            "warnings": [dict(w) for w in self.warnings], "significance": self.significance,
            "reasons": list(self.reasons),
        }


# ---------------------------------------------------------------------------
# Time occupancy (availability minus busy time), capacity and spacing
# ---------------------------------------------------------------------------

def _day(value: str) -> date:
    return date.fromisoformat(value[:10])


def _minute(value: str) -> int:
    return to_minutes(value[11:16])


_at = at_minute  # a session ending at 24:00 is stored as the next day's 00:00


class _Calendar:
    """The owner's occupied time while a proposal is being built. Sessions are keyed by id so a
    session being moved or cancelled can be released first."""

    def __init__(self, context: AdaptationContext, now: datetime, config: SchedulerConfig):
        self.now, self.config = now, config
        self.availability = list(context.availability)
        # A scheduled session whose time is over (missed) neither blocks time nor uses the day's budget.
        nowiso = now.isoformat()
        self.sessions = {s["session_id"]: s for s in context.busy_sessions
                         if not (s["status"] == "scheduled" and s["scheduled_end"] <= nowiso)}
        self._placed = 0

    def release(self, session_id: str) -> None:
        self.sessions.pop(session_id, None)

    def occupy(self, document_id: str, activity: str, start: str, end: str, duration: int) -> None:
        """`activity` is the activity key ("summary+flashcards" for a combined session)."""
        self._placed += 1
        self.sessions[f"__proposed_{self._placed}"] = {
            "session_id": f"__proposed_{self._placed}", "document_id": document_id,
            "activity_type": activity.split("+")[0], "activities": tuple(activity.split("+")),
            "scheduled_start": start, "scheduled_end": end, "duration_minutes": duration,
        }

    def _on(self, day: date) -> list[dict]:
        return [s for s in self.sessions.values() if _day(s["scheduled_start"]) == day]

    def has_document_on(self, day: date, document_id: str) -> bool:
        return any(s["document_id"] == document_id for s in self._on(day))

    def within_availability(self, start: str, end: str) -> bool:
        day = _day(start)
        windows = free_minutes_by_date(day, day, self.availability, [])[day]
        return any(a <= _minute(start) and end_minute(start, end) <= b for a, b in windows)

    def overlaps(self, start: str, end: str, ignore: str | None = None) -> bool:
        return any(s["session_id"] != ignore and s["scheduled_start"] < end and s["scheduled_end"] > start
                   for s in self.sessions.values())

    def find_on(self, day: date, document_id: str, activity: str, duration: int,
                not_before: str | None = None) -> tuple[str, str] | None:
        """A slot on `day` (starting at/after `not_before`) honouring availability, busy time
        (+gap), the daily comfortable target, heavy-session and per-document limits -- or None."""
        config, sessions = self.config, self._on(day)
        if sum(s["duration_minutes"] for s in sessions) + duration > config.daily_target_minutes:
            return None
        heavy = is_heavy(activity.split("+"), config)
        if heavy and sum(_heavy_session(s, config) for s in sessions) >= config.max_heavy_sessions_per_day:
            return None
        if sum(s["document_id"] == document_id for s in sessions) >= config.max_sessions_per_document_per_day:
            return None
        free = free_minutes_by_date(day, day, self.availability, [], now=self.now if day == self.now.date() else None)[day]
        for s in sessions:
            gap = config.heavy_gap_minutes if heavy and _heavy_session(s, config) else config.session_gap_minutes
            free = subtract_minute_interval(free, _minute(s["scheduled_start"]) - gap,
                                           end_minute(s["scheduled_start"], s["scheduled_end"]) + gap)
        if not_before is not None and _day(not_before) == day:
            free = subtract_minute_interval(free, 0, _minute(not_before))
        align = config.slot_alignment_minutes
        for start, end in free:
            candidate = -(-start // align) * align
            if candidate + duration <= end:
                return _at(day, candidate), _at(day, candidate + duration)
        return None


# ---------------------------------------------------------------------------
# Reconciling one document
# ---------------------------------------------------------------------------

@dataclass
class _Outcome:
    added: list = field(default_factory=list)
    moved: list = field(default_factory=list)
    cancelled: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    reasons: list = field(default_factory=list)


def _heavy_session(session: dict, config: SchedulerConfig) -> bool:
    activities = session.get("activities") or combined.activity_types(session["activity_type"], session.get("steps"))
    return is_heavy(activities, config)


def _label(activity: str) -> str:
    return " + ".join(_ACTIVITY_NAMES.get(part, part) for part in activity.split("+"))


def _matches(step: _Step, session: dict) -> bool:
    if step.parts or session.get("steps"):
        # A combined session is the step of the same two activities, and only that step.
        return step.key == combined.activity_key(session["activity_type"], session.get("steps"))
    if step.activity_type == "review" and step.kind == "review" and session["activity_type"] == "flashcards":
        # Flashcard practice already planned is a valid review: keep it.
        return session.get("reason") != REASON_FINAL_REVIEW
    if step.activity_type == "flashcards" and session["activity_type"] == "written_quiz":
        # A Written Quiz planned before recall practice moved to the flashcards still covers it.
        return True
    if step.activity_type != session["activity_type"]:
        return False
    if step.activity_type == "review":   # a final review and a regular review are different steps
        return (step.kind == "final") == (session.get("reason") == REASON_FINAL_REVIEW)
    return True


def _search_days(ready: date, latest: date, preferred: date | None) -> list[date]:
    """Days to try: from the preferred day (the session's own day, when moving) forward, then back
    towards `ready`; otherwise simply ready..latest."""
    if latest < ready:
        return []
    days = [ready + timedelta(days=offset) for offset in range((latest - ready).days + 1)]
    if preferred is None or not ready <= preferred <= latest:
        return days
    return [d for d in days if d >= preferred] + [d for d in reversed(days) if d < preferred]


def _reconcile_document(material: MaterialContext, steps: list[_Step], future: list[dict], calendar: _Calendar,
                        outcome: _Outcome, *, can_add, cancel_unmatched: bool,
                        prefer_same_day: bool, replaces: dict | None, why: str,
                        config: AdaptationConfig, spread_until: date | None = None,
                        avoid_same_day: bool = False) -> tuple[set, set]:
    """Walk the document's needed steps in order, reusing its existing future sessions. Returns
    (kept session ids, touched session ids).

    `spread_until` paces new-material ("learn") steps that are added or moved: each prefers a day at
    least `interval` days after the previous one, spreading them over the days up to `spread_until`
    (as the initial plan does). `avoid_same_day` prefers days the document has no session on yet."""
    title = material.state.title
    deadline = date.fromisoformat(material.deadline) if material.deadline else None
    unused = sorted(future, key=lambda s: (s["scheduled_start"], s["session_id"]))
    kept, touched = set(), set()
    last_date, last_end = None, None
    paced = [step for step in steps if step.kind == "learn"]   # reviews keep their own dates
    interval = 0
    if spread_until is not None and paced:
        start = max(calendar.now.date(), paced[0].earliest)
        if spread_until > start:
            interval = max(1, ((spread_until - start).days + 1) // len(paced))

    def soft_from(step: _Step, ready: date, latest: date) -> date | None:
        if not interval or step.kind != "learn" or last_date is None:
            return None
        day = max(ready, last_date + timedelta(days=interval))
        return day if day <= min(latest, spread_until) else None

    def next_existing() -> date | None:
        return _day(unused[0]["scheduled_start"]) if unused else None

    for step in steps:
        ready = step.earliest if last_date is None else max(step.earliest, last_date + timedelta(days=step.gap_days))
        if last_end is not None and ready < _day(last_end):
            ready = _day(last_end)
        latest = step.latest
        match = next((s for s in unused if _matches(step, s)), None)
        if match is not None and match.get("manual_edit"):
            # The learner's own choice: kept exactly as set, whatever the rules would prefer.
            unused.remove(match)
            kept.add(match["session_id"])
            day = _day(match["scheduled_start"])
            # Same boundary as a manual edit (study_placement.validate_window): the deadline day itself is allowed.
            if (deadline is not None and day > deadline) or not calendar.within_availability(
                    match["scheduled_start"], match["scheduled_end"]):
                _warn_manual(outcome, material, match, deadline)
            last_date, last_end = day, match["scheduled_end"]
            continue
        if match is not None:
            unused.remove(match)
            day = _day(match["scheduled_start"])
            keep_latest = latest if deadline else max(latest, day)
            valid = (ready <= day <= keep_latest and (last_end is None or match["scheduled_start"] >= last_end)
                     and calendar.within_availability(match["scheduled_start"], match["scheduled_end"])
                     and not calendar.overlaps(match["scheduled_start"], match["scheduled_end"], ignore=match["session_id"]))
            if valid:
                kept.add(match["session_id"])
                last_date, last_end = day, match["scheduled_end"]
                continue
            calendar.release(match["session_id"])
            slot = _place(calendar, material.document_id, step.key, match["duration_minutes"], ready, latest,
                          day if prefer_same_day else None, last_end, soft_from(step, ready, latest), avoid_same_day,
                          next_existing())
            touched.add(match["session_id"])
            if slot is None:
                message = (f'The {_label(step.key)} session for "{title}" on {match["scheduled_start"][:16].replace("T", " ")} '
                           f"no longer fits" + (f" before {deadline.isoformat()}" if deadline else "") + ".")
                outcome.cancelled.append(CancelledSession(match["session_id"], material.document_id, step.activity_type,
                                                          match["scheduled_start"], message))
                outcome.warnings.append({"code": "no_slot_before_deadline" if deadline else "no_available_slot",
                                         "document_id": material.document_id, "activity_type": step.activity_type})
                outcome.reasons.append(message)
                continue
            message = f'Move the {_label(step.key)} session for "{title}" to {slot[0][:16].replace("T", " ")}: {why}.'
            outcome.moved.append(MovedSession(match["session_id"], material.document_id, step.activity_type,
                                              match["scheduled_start"], match["scheduled_end"], slot[0], slot[1], message))
            outcome.reasons.append(message)
            calendar.occupy(material.document_id, step.key, *slot, match["duration_minutes"])
            last_date, last_end = _day(slot[0]), slot[1]
            continue
        if not can_add(step):
            continue
        # A new session (a replacement included) is never shorter than the minimum; moves keep their length.
        minutes = at_least_minimum(step.duration)
        slot = _place(calendar, material.document_id, step.key, minutes, ready, latest, None, last_end,
                      soft_from(step, ready, latest), avoid_same_day, next_existing())
        if slot is None:
            outcome.warnings.append({"code": "no_slot_before_deadline" if deadline else "no_available_slot",
                                     "document_id": material.document_id, "activity_type": step.activity_type})
            outcome.reasons.append(f'No time left to add a {_label(step.key)} session for "{title}"'
                                   + (f" before {deadline.isoformat()}" if deadline else "") + ".")
            continue
        replaced = (replaces if replaces and combined.activity_key(replaces["activity_type"], replaces.get("steps")) == step.key
                    else None)
        reason_code = REASON_RESCHEDULED if replaced else step.reason_code
        message = (f'Replace the {"skipped" if replaced and replaced.get("status") == "skipped" else "missed"} '
                   f'{_label(step.key)} session for "{title}".' if replaced else step.message)
        outcome.added.append(AddedSession(material.document_id, step.activity_type, slot[0], slot[1], minutes,
                                          reason_code, message, step.artifact_id,
                                          replaced["session_id"] if replaced else None, steps=step.steps()))
        outcome.reasons.append(f"Add: {message}")
        calendar.occupy(material.document_id, step.key, *slot, minutes)
        last_date, last_end = _day(slot[0]), slot[1]

    for session in unused:
        if cancel_unmatched and not session.get("manual_edit"):
            calendar.release(session["session_id"])
            touched.add(session["session_id"])
            message = f'Cancel the {_label(_session_key(session))} session for "{title}": {why}, it is no longer needed.'
            outcome.cancelled.append(CancelledSession(session["session_id"], material.document_id,
                                                      session["activity_type"], session["scheduled_start"], message))
            outcome.reasons.append(message)
        else:
            kept.add(session["session_id"])
    return kept, touched


def _warn_manual(outcome: _Outcome, material: MaterialContext, session: dict, deadline: date | None) -> None:
    outcome.warnings.append({"code": "manual_session_conflict", "document_id": material.document_id,
                             "session_id": session["session_id"], "activity_type": session["activity_type"]})
    outcome.reasons.append(
        f'You set the {_label(session["activity_type"])} session for "{material.state.title}" on '
        f'{session["scheduled_start"][:16].replace("T", " ")} yourself, so it stays as it is, but it is '
        + ("after the deadline." if deadline is not None and _day(session["scheduled_start"]) > deadline
           else "no longer inside your available time.") + " Move it if you want.")


def _place(calendar: _Calendar, document_id: str, activity: str, duration: int, ready: date, latest: date,
           preferred: date | None, after: str | None, soft_from: date | None = None,
           avoid_same_day: bool = False, soft_before: date | None = None) -> tuple[str, str] | None:
    """The first usable slot for a step between `ready` and `latest` (never before today, never
    before the document's previous step ends). Balanced first -- from `soft_from` on and/or on a
    day without another session of this document, but before `soft_before` (the document's next
    existing session, so balancing never pushes it around) -- then, failing that, the first valid slot."""
    days = _search_days(max(ready, calendar.now.date()), latest, preferred)
    if soft_from is not None or avoid_same_day:
        for day in days:
            if (soft_from is not None and day < soft_from) or (avoid_same_day and calendar.has_document_on(day, document_id)):
                continue
            if soft_before is not None and day >= soft_before:
                continue
            slot = calendar.find_on(day, document_id, activity, duration, not_before=after)
            if slot:
                return slot
    for day in days:
        slot = calendar.find_on(day, document_id, activity, duration, not_before=after)
        if slot:
            return slot
    return None


def _add_followups(material: MaterialContext, missing: list[_Step], existing: dict, calendar: _Calendar,
                   outcome: _Outcome, config: SchedulerConfig) -> None:
    """Propose the missing after-quiz Review / Quiz Retry in free time only: the Review before the
    retry (before an existing retry, after an existing review), the retry on a later day when there
    is room, else later the same day. Nothing that is planned moves; what does not fit becomes a
    warning with a clear message, and a retry is never proposed without a review before it."""
    title = material.state.title
    deadline = material.deadline
    review_end = existing["review"]["scheduled_end"] if "review" in existing else None
    retry_start = existing["quiz_retry"]["scheduled_start"] if "quiz_retry" in existing else None
    for step in missing:
        minutes = at_least_minimum(step.duration)
        if step.activity_type == "review":
            slot = _first_slot(calendar, material.document_id, step.key, minutes, step.earliest, step.latest,
                               after=None, before=retry_start)
        else:
            ready = max(step.earliest, _day(review_end)) if review_end else step.earliest
            prefer = _day(review_end) + timedelta(days=step.gap_days) if review_end else None
            slot = _first_slot(calendar, material.document_id, step.key, minutes, ready, step.latest,
                               after=review_end, before=None, prefer_from=prefer)
        if slot is None:
            for left in missing[missing.index(step):]:
                message = (f'No free time for a {_label(left.key)} session for "{title}"'
                           + (f" before the deadline ({deadline})" if deadline else " in the next weeks")
                           + ". Your other sessions were kept as they are: add available time, or drag it "
                           "from the Study Queue.")
                outcome.warnings.append({"code": "no_slot_before_deadline" if deadline else "no_available_slot",
                                         "document_id": material.document_id, "activity_type": left.activity_type,
                                         "message": message})
                outcome.reasons.append(message)
            return
        outcome.added.append(AddedSession(material.document_id, step.activity_type, slot[0], slot[1], minutes,
                                          step.reason_code, step.message, step.artifact_id))
        outcome.reasons.append(f"Add: {step.message}")
        calendar.occupy(material.document_id, step.key, *slot, minutes)
        if step.activity_type == "review":
            review_end = slot[1]


def _first_slot(calendar: _Calendar, document_id: str, activity: str, duration: int, ready: date, latest: date, *,
                after: str | None, before: str | None, prefer_from: date | None = None) -> tuple[str, str] | None:
    """The earliest valid slot from `ready` through `latest` that starts at/after `after` and ends
    by `before` -- days from `prefer_from` first when given."""
    days = _search_days(max(ready, calendar.now.date()), latest, None)
    if prefer_from is not None:
        days = [d for d in days if d >= prefer_from] + [d for d in days if d < prefer_from]
    for day in days:
        slot = calendar.find_on(day, document_id, activity, duration, not_before=after)
        if slot and (before is None or slot[1] <= before):
            return slot
    return None


def _session_as_step(session: dict, deadline: date | None, horizon_end: date, today: date) -> _Step:
    latest = max(today, deadline - timedelta(days=1)) if deadline else max(horizon_end, _day(session["scheduled_start"]))
    parts = tuple((step["activity_type"], step["duration_minutes"], step.get("artifact_id"))
                  for step in session.get("steps") or ())
    return _Step(session["activity_type"], session.get("reason") or "", "", session["duration_minutes"],
                 "final" if session.get("reason") == REASON_FINAL_REVIEW else "planned", today, latest, parts=parts)


def _session_key(session: dict) -> str:
    return combined.activity_key(session["activity_type"], session.get("steps"))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def propose_adaptation(context: AdaptationContext, config: AdaptationConfig = DEFAULT_ADAPTATION_CONFIG) -> AdaptationResult:
    now, utc_offset = resolve_clock(context.now, context.utc_offset)
    now = now.replace(second=0, microsecond=0)
    today, nowiso = now.date(), now.isoformat()
    scheduler = config.scheduler
    horizon_end = today + timedelta(days=scheduler.default_horizon_days)
    trigger = context.trigger
    materials = {m.document_id: m for m in context.materials}
    sessions = {s["session_id"]: s for s in context.plan_sessions}
    future = sorted((s for s in context.plan_sessions if s["status"] == "scheduled" and s["scheduled_start"] >= nowiso),
                    key=lambda s: (s["scheduled_start"], s["session_id"]))
    by_document: dict[str, list] = {}
    for session in future:
        by_document.setdefault(session["document_id"], []).append(session)

    calendar = _Calendar(context, now, scheduler)
    outcome = _Outcome()
    touched: set = set()

    def steps_for(material: MaterialContext) -> list[_Step]:
        own = [s for s in context.plan_sessions if s["document_id"] == material.document_id]
        rules = replace(scheduler, combine_sessions=False) if combined.keeps_single_sessions(own) else scheduler
        steps = _build_steps(planning_material(material, own), today,
                             min(horizon_end, today + timedelta(days=scheduler.max_horizon_days)), utc_offset, rules)
        # A quiz step still to do in a combined session under way is not planned a second time.
        for activity in combined.in_flight_activities(own):
            match = next((step for step in steps if step.key == activity), None)
            if match is not None and activity not in ("summary", "flashcards"):
                steps.remove(match)
        return steps

    def balanced(material: MaterialContext) -> bool:
        """Every document is balanced (the planner's one strategy) unless the engine's earliest-first
        switch is set (tests only)."""
        return scheduler.spread_sessions

    def spread_until(material: MaterialContext, steps: list[_Step]) -> date | None:
        if not balanced(material):
            return None
        deadline = date.fromisoformat(material.deadline) if material.deadline else None
        return spread_end(deadline, target_date(material, today), steps, today, horizon_end, scheduler)

    def document_of(document_id: str) -> MaterialContext:
        if document_id not in materials:
            raise ValueError("That document is not part of this study plan.")
        return materials[document_id]

    if trigger.kind == "quiz_completed":
        material = document_of(trigger.document_id)
        result = material.state.quiz.latest_completed
        if result is None:
            outcome.warnings.append({"code": "no_completed_quiz", "document_id": material.document_id})
        else:
            own = [s for s in context.plan_sessions if s["document_id"] == material.document_id]
            missing, existing = after_quiz_followups(material, own, now, utc_offset, scheduler)
            if material.state.state_reason.code != "low_quiz_score":
                outcome.reasons.append(f'Latest quiz on "{material.state.title}" scored {result.percentage:g}%: '
                                       "your schedule stays as it is.")
            elif not missing:
                outcome.reasons.append(f'Latest quiz on "{material.state.title}" scored {result.percentage:g}%: '
                                       "a review and a quiz retry are already planned.")
            else:
                _add_followups(material, missing, existing, calendar, outcome, scheduler)

    elif trigger.kind in ("session_missed", "session_skipped"):
        session = sessions.get(trigger.session_id)
        if session is None:
            raise ValueError("That session is not part of this study plan.")
        if trigger.kind == "session_skipped" and session["status"] != "skipped":
            raise ValueError("That session has not been skipped.")
        already_replaced = trigger.kind == "session_missed" and session["status"] == "rescheduled"
        if trigger.kind == "session_missed" and not already_replaced and not (
                session["status"] == "missed" or (session["status"] == "scheduled" and session["scheduled_end"] <= nowiso)):
            raise ValueError("That session is not missed: it is not a scheduled session whose time has passed.")
        material = document_of(session["document_id"])
        steps = [] if already_replaced else steps_for(material)
        label = "skipped" if trigger.kind == "session_skipped" else "missed"
        if already_replaced:
            outcome.reasons.append(f'The missed {_label(_session_key(session))} session of "{material.state.title}" '
                                   "was already rescheduled.")
        elif not any(step.key == _session_key(session) for step in steps):
            outcome.reasons.append(f'No replacement for the {label} {_label(_session_key(session))} session of '
                                   f'"{material.state.title}": it is no longer needed.')
        else:
            added_once = []

            def can_add(step, activity=_session_key(session)):
                if step.key != activity or added_once:
                    return False
                added_once.append(step)
                return True

            _, changed = _reconcile_document(material, steps, by_document.get(material.document_id, []), calendar,
                                             outcome, can_add=can_add, cancel_unmatched=False, prefer_same_day=False, replaces=session,
                                             why=f"to make room after the {label} session", config=config,
                                             avoid_same_day=balanced(material))
            touched |= changed
            if not added_once:
                outcome.reasons.append(f'The {label} {_label(_session_key(session))} session of "{material.state.title}" '
                                       "is already covered by a later session.")

    elif trigger.kind == "deadline_changed":
        material = document_of(trigger.document_id)
        deadline = material.deadline
        if deadline and date.fromisoformat(deadline) < today:
            outcome.warnings.append({"code": "deadline_passed", "document_id": material.document_id, "deadline": deadline})
        else:
            why = f"the deadline is now {deadline}" if deadline else "the deadline was removed"
            steps = steps_for(material)
            _, changed = _reconcile_document(material, steps, by_document.get(material.document_id, []),
                                             calendar, outcome, can_add=lambda step: True, cancel_unmatched=True,
                                             prefer_same_day=True, replaces=None, why=why,
                                             config=config, spread_until=spread_until(material, steps),
                                             avoid_same_day=balanced(material))
            touched |= changed

    elif trigger.kind == "materials_added":
        # Materials added to an accepted plan (Add Material): propose sessions for each
        # material that has no session in this plan yet, in free time only -- every existing session
        # (accepted, manually edited, completed) stays exactly where it is and only blocks time.
        planned = {s["document_id"] for s in context.plan_sessions}
        if not planned:
            outcome.reasons.append("This plan has no accepted sessions yet: its suggestions come from the plan preview.")
        for material in context.materials if planned else ():
            if material.document_id in planned or trigger.document_id not in (None, material.document_id):
                continue
            if material.deadline and date.fromisoformat(material.deadline) < today:
                outcome.warnings.append({"code": "deadline_passed", "document_id": material.document_id,
                                         "deadline": material.deadline})
                continue
            steps = steps_for(material)
            _, changed = _reconcile_document(material, steps, [], calendar, outcome, can_add=lambda step: True,
                                             cancel_unmatched=False, prefer_same_day=False,
                                             replaces=None, why="new material", config=config,
                                             spread_until=spread_until(material, steps), avoid_same_day=balanced(material))
            touched |= changed

    else:  # availability_changed: move only the sessions that no longer fit; nothing is added or cancelled lightly
        for document_id in sorted(by_document):
            material = materials.get(document_id)
            if material is None:
                continue
            deadline = date.fromisoformat(material.deadline) if material.deadline else None
            items = by_document[document_id]
            invalid = [s for s in items if not calendar.within_availability(s["scheduled_start"], s["scheduled_end"])
                       or calendar.overlaps(s["scheduled_start"], s["scheduled_end"], ignore=s["session_id"])]
            for session in [s for s in invalid if s.get("manual_edit")]:   # set by hand: warn, never move
                _warn_manual(outcome, material, session, deadline)
            invalid = [s for s in invalid if not s.get("manual_edit")]
            items = [s for s in items if not s.get("manual_edit")]
            if not invalid:
                continue
            steps = [_session_as_step(s, deadline, horizon_end, today) for s in items]
            _, changed = _reconcile_document(material, steps, items, calendar, outcome, can_add=lambda step: False,
                                             cancel_unmatched=False, prefer_same_day=True,
                                             replaces=None, why="its time is no longer available", config=config)
            touched |= changed

    documents = ({a.document_id for a in outcome.added} | {m.document_id for m in outcome.moved}
                 | {c.document_id for c in outcome.cancelled})
    changes = len(outcome.added) + len(outcome.moved) + len(outcome.cancelled)
    significance = ("small" if changes <= config.small_max_changes and len(documents) <= config.small_max_documents
                    else "large")
    if not changes and not outcome.reasons:
        outcome.reasons.append("No changes needed: the plan still fits.")
    return AdaptationResult(
        trigger=trigger, added=tuple(outcome.added), moved=tuple(outcome.moved), cancelled=tuple(outcome.cancelled),
        unchanged_count=sum(1 for s in future if s["session_id"] not in touched),
        warnings=tuple(outcome.warnings), significance=significance, reasons=tuple(outcome.reasons),
    )
