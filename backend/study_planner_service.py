"""Study Planner business logic: the deterministic task scheduler and the Study Buffer calculation, plus
the document-centric plan helpers. Persistence lives in study_planner_store.py; minute-of-day interval math
lives in study_time.py.

Deliberately LLM-free -- the scheduler only ever places blocks inside user-selected
availability, never after the deadline, and never overlapping an already-busy block.
"""

from datetime import date, datetime, timedelta

from backend import study_planner_store
from backend.document_study_state import get_document_study_state
from backend.indexed_document_store import get_indexed_document
from backend.study_scheduler_contracts import MaterialContext, SchedulingContext
from backend.study_time import at_minute, free_minutes_by_date

MIN_BLOCK_MINUTES = 30
PREFERRED_BLOCK_MINUTES = 60
MAX_BLOCK_MINUTES = 90
MAX_ESTIMATED_MINUTES = 100_000


# ---------------------------------------------------------------------------
# Free-time totals and block allocation (interval math itself lives in study_time.py)
# ---------------------------------------------------------------------------

def total_free_minutes(free_by_date: dict[date, list[tuple[int, int]]]) -> int:
    return sum(end - start for intervals in free_by_date.values() for start, end in intervals)


def _flatten_intervals(free_by_date: dict[date, list[tuple[int, int]]]) -> list[tuple[date, int, int]]:
    flattened = []
    for day in sorted(free_by_date):
        for start, end in free_by_date[day]:
            if end > start:
                flattened.append((day, start, end))
    return flattened


def allocate_blocks(
    remaining_minutes: int, free_by_date: dict[date, list[tuple[int, int]]],
) -> tuple[list[dict], int]:
    """Deterministically carve `remaining_minutes` of study time out of the given free
    intervals. Round-robins across intervals/days (one block per interval per pass) so blocks
    spread across days when practical instead of stacking into one long same-day session.
    Returns (allocations, shortage_minutes); shortage_minutes > 0 means the available time could
    not cover the full request -- callers must report that, never invent time outside it.
    """
    intervals = _flatten_intervals(free_by_date)
    cursors = [start for _, start, _ in intervals]
    ends = [end for _, _, end in intervals]
    days = [day for day, _, _ in intervals]
    allocations: list[dict] = []
    remaining = remaining_minutes
    progressed = True
    while remaining > 0 and progressed:
        progressed = False
        for index in range(len(intervals)):
            if remaining <= 0:
                break
            free_here = ends[index] - cursors[index]
            if free_here < MIN_BLOCK_MINUTES:
                continue
            block_len = min(PREFERRED_BLOCK_MINUTES, remaining, free_here, MAX_BLOCK_MINUTES)
            leftover_after = remaining - block_len
            # Absorb a too-small remainder into this block rather than leaving an unusable
            # sub-30-minute sliver for a later pass, as long as it still respects the max.
            if 0 < leftover_after < MIN_BLOCK_MINUTES and block_len + leftover_after <= min(MAX_BLOCK_MINUTES, free_here):
                block_len += leftover_after
            block_len = max(MIN_BLOCK_MINUTES, min(block_len, MAX_BLOCK_MINUTES, free_here, remaining))
            block_start = cursors[index]
            block_end = block_start + block_len
            allocations.append({"date": days[index], "start_minute": block_start, "end_minute": block_end,
                                 "planned_minutes": block_len})
            cursors[index] = block_end
            remaining -= block_len
            progressed = True
    return allocations, max(0, remaining)


_combine = at_minute  # a block ending at 24:00 is stored as the next day's 00:00


def _default_block_objective(task: dict) -> str:
    """Deterministic, LLM-free learning objective for a task's block."""
    title = task["title"]
    if task.get("document_id"):
        return f'Review material for "{title}" and reinforce what you have covered so far.'
    return f'Make focused progress on "{title}".'


def compute_schedule(task: dict, availability: list[dict], existing_blocks: list[dict],
                      now: datetime | None = None) -> dict:
    """Pure scheduling computation (no persistence) -- used directly by generate_schedule and
    by tests. Returns a structured result with status "on_track" or "schedule_risk".

    `now` is a NAIVE LOCAL datetime (the same wall-clock frame every planner time is stored in --
    see study_planner_store/frontend for the contract) representing "the current moment" for the
    purpose of excluding already-elapsed availability today. It should come from the caller's
    own local clock (the browser, ultimately) rather than being assumed from the server's -- a
    server running in a different timezone (e.g. Kaggle) must never decide what is "already
    past" for the user. Defaults to the server's local clock only when the caller has none.
    """
    now = now or datetime.now()
    today = now.date()
    deadline = date.fromisoformat(task["deadline"])
    required_minutes = int(task["remaining_minutes"])
    if deadline < today:
        return {
            "status": "schedule_risk", "available_minutes": 0, "required_minutes": required_minutes,
            "study_buffer": -required_minutes, "shortage_minutes": required_minutes, "blocks": [],
        }
    free_by_date = free_minutes_by_date(today, deadline, availability, existing_blocks, now=now)
    available_minutes = total_free_minutes(free_by_date)
    allocations, shortage = allocate_blocks(required_minutes, free_by_date)
    study_buffer = available_minutes - required_minutes
    objective = _default_block_objective(task)
    blocks = [
        {
            "title": f"{task['title']} - Session {index}",
            "document_id": task.get("document_id"),
            "start_at": _combine(allocation["date"], allocation["start_minute"]),
            "end_at": _combine(allocation["date"], allocation["end_minute"]),
            "planned_minutes": allocation["planned_minutes"],
            "objective": objective, "study_goal": task["title"],
        }
        for index, allocation in enumerate(allocations, start=1)
    ]
    return {
        "status": "schedule_risk" if shortage > 0 else "on_track",
        "available_minutes": available_minutes, "required_minutes": required_minutes,
        "study_buffer": study_buffer, "shortage_minutes": shortage, "blocks": blocks,
    }


# ---------------------------------------------------------------------------
# Service entry points (persistence + validation)
# ---------------------------------------------------------------------------

def create_task(owner_id: str, title: str, deadline: str, estimated_minutes: int,
                 document_id: str | None = None) -> dict:
    title = str(title or "").strip()
    if not title:
        raise ValueError("Task title is required.")
    try:
        date.fromisoformat(deadline)
    except ValueError as error:
        raise ValueError("deadline must be an ISO date (YYYY-MM-DD).") from error
    estimated_minutes = int(estimated_minutes)
    if not 0 < estimated_minutes <= MAX_ESTIMATED_MINUTES:
        raise ValueError("estimated_minutes must be a positive number of minutes.")
    return study_planner_store.create_task(
        owner_id, title, deadline, estimated_minutes, document_id=document_id or None,
    )


def generate_schedule(owner_id: str, task_id: str, now: datetime | None = None,
                       reason: str = "initial") -> dict:
    task = study_planner_store.get_task(owner_id, task_id)
    if not task:
        raise ValueError("Study task not found.")
    availability = study_planner_store.list_availability(owner_id)
    existing_blocks = study_planner_store.list_blocks(owner_id)  # shared calendar, all tasks
    result = compute_schedule(task, availability, existing_blocks, now=now)
    # Replace this task's still-unlocked suggested blocks with the fresh plan. Confirmed,
    # completed, missed, and locked blocks are never silently touched.
    study_planner_store.delete_unlocked_suggested_blocks_for_task(owner_id, task_id)
    saved_blocks = (
        study_planner_store.create_blocks(owner_id, task_id, result["blocks"])
        if result["blocks"] else []
    )
    study_planner_store.record_schedule_run(owner_id, task_id, reason=reason)
    return {**result, "blocks": saved_blocks}


def regenerate_schedule(owner_id: str, task_id: str, now: datetime | None = None) -> dict:
    """Orchestration-only re-run of generate_schedule for a task that may already have blocks:
    removes stale suggested/unlocked blocks (never a completed, confirmed, or locked one), then
    schedules fresh blocks with the UNCHANGED scheduler over current availability. No scheduling,
    workload-allocation, or availability-calculation logic is touched -- this only decides which
    already-persisted blocks are cleared before generate_schedule runs."""
    return generate_schedule(owner_id, task_id, now=now, reason="regenerate")


def accept_plan(owner_id: str, task_id: str) -> list[dict]:
    task = study_planner_store.get_task(owner_id, task_id)
    if not task:
        raise ValueError("Study task not found.")
    return study_planner_store.accept_blocks_for_task(owner_id, task_id)


def edit_block(owner_id: str, block_id: str, start_at: str | None = None,
                end_at: str | None = None) -> dict:
    """A user-initiated move/resize (both start and end may change, so duration can change too).
    Always marks the block locked so future schedule regeneration for this task never silently
    overwrites it. Validates end > start, that the new range stays inside the owner's selected
    availability, and that it does not overlap another busy (confirmed/completed/locked) block.
    """
    block = study_planner_store.get_block(owner_id, block_id)
    if not block:
        raise ValueError("Study block not found.")
    if block["status"] in {"completed", "missed"}:
        raise ValueError("Cannot edit a completed or missed study block.")
    new_start = start_at or block["start_at"]
    new_end = end_at or block["end_at"]
    start_dt = datetime.fromisoformat(new_start)
    end_dt = datetime.fromisoformat(new_end)
    if end_dt <= start_dt:
        raise ValueError("end_at must be after start_at.")
    if start_dt.date() != end_dt.date():
        raise ValueError("A study block must start and end on the same day.")

    availability = study_planner_store.list_availability(owner_id)
    day_free = free_minutes_by_date(start_dt.date(), start_dt.date(), availability, [])[start_dt.date()]
    start_minute = start_dt.hour * 60 + start_dt.minute
    end_minute = end_dt.hour * 60 + end_dt.minute
    if not any(free_start <= start_minute and end_minute <= free_end for free_start, free_end in day_free):
        raise ValueError("The requested time is outside your selected availability.")

    for other in study_planner_store.list_blocks(owner_id):
        if other["block_id"] == block_id:
            continue
        if other["status"] not in {"confirmed", "completed"} and not other["locked"]:
            continue
        other_start = datetime.fromisoformat(other["start_at"])
        other_end = datetime.fromisoformat(other["end_at"])
        if start_dt < other_end and other_start < end_dt:
            raise ValueError("This time overlaps another study block.")

    changes = {
        "locked": True, "start_at": new_start, "end_at": new_end,
        "planned_minutes": int((end_dt - start_dt).total_seconds() // 60),
    }
    return study_planner_store.update_block(owner_id, block_id, changes)


def add_plan_material(owner_id: str, plan_id: str, document_id: str, deadline: str | None = None,
                      familiarity: str | None = None, goal_type: str | None = None,
                      target_date: str | None = None) -> dict:
    """Document-centric planner: add one of the owner's indexed documents (a study pack) to a
    plan. Validates document ownership here; field validation lives in the store."""
    if not document_id or not get_indexed_document(owner_id, document_id):
        raise ValueError("Document not found.")
    return study_planner_store.add_material(
        owner_id, plan_id, document_id, deadline=deadline or None, familiarity=familiarity or None,
        goal_type=goal_type or None, target_date=target_date or None,
    )


class PlanModelRequiredError(ValueError):
    """A plan created before plans recorded a model cannot be planned or adapted: its sessions are
    kept, and the learner decides whether to start a replacement plan for a model."""

    def __init__(self, plan: dict):
        super().__init__("This plan was created before study plans recorded a model, so it is no longer "
                         "planned automatically. Its sessions are kept. Start a new plan to keep planning.")
        self.plan = plan


def build_scheduling_context(owner_id: str, plan_id: str, now: datetime | None = None,
                             utc_offset: timedelta | None = None, availability: list[dict] | None = None) -> SchedulingContext:
    """Assemble the read-only SchedulingContext the scheduler consumes for one plan: each
    material with its DocumentStudyState, the owner's availability, and sessions (any plan) that
    already occupy time from today on -- see study_planner_store.list_busy_sessions: an archived
    plan's still-scheduled sessions no longer block. No scheduling decisions are made here.

    `now` is the learner's local time (from the browser); pass their `utc_offset` alongside a naive
    `now` (study_plan_api_service derives it from the browser's utc_offset_minutes). No offset is
    ever inferred from the server's timezone:
    without one the context carries utc_offset=None (unknown). A missing `now` still falls back to
    the server's clock, as the rest of the planner does.

    `availability` overrides the owner's stored availability rows (e.g. with Google Calendar busy
    rows added, see google_calendar_sync.planner_availability).

    A material whose document no longer exists is skipped (it has no state to plan from).

    Each state is the plan's model's (its summaries, flashcards, quizzes and scores only), so
    planning and adaptation never use another model's work. A plan without a model (created before
    plans had one) is never planned: that would mix every model's results (PlanModelRequiredError)."""
    plan = study_planner_store.get_plan(owner_id, plan_id)
    if not plan:
        raise ValueError("Study plan not found.")
    if not plan.get("model_id"):
        raise PlanModelRequiredError(plan)
    now = now or datetime.now()
    materials = []
    for material in study_planner_store.list_materials(owner_id, plan_id):
        state = get_document_study_state(owner_id, material["document_id"], plan_id=plan_id, model_id=plan.get("model_id"))
        if state is not None:
            materials.append(MaterialContext(material=material, state=state))
    return SchedulingContext(
        owner_id=owner_id, plan_id=plan_id, now=now, utc_offset=utc_offset, materials=tuple(materials),
        availability=tuple(study_planner_store.list_availability(owner_id) if availability is None else availability),
        busy_sessions=tuple(study_planner_store.list_busy_sessions(owner_id, start_from=now.date().isoformat())),
    )


# ---------------------------------------------------------------------------
# Completion tracking (Phase 3: progress tracking, prep for adaptive scheduling)
# ---------------------------------------------------------------------------

def complete_block(owner_id: str, block_id: str, actual_minutes: int | None = None) -> dict:
    """Mark a study block completed and roll its minutes off its task's remaining minutes. Idempotent
    guard: a block already completed cannot be completed again, so its minutes are never double-counted."""
    block = study_planner_store.get_block(owner_id, block_id)
    if not block:
        raise ValueError("Study block not found.")
    if block["completion_status"] == "completed":
        raise ValueError("Study block is already completed.")
    minutes = int(actual_minutes) if actual_minutes is not None else block["planned_minutes"]
    if minutes < 0:
        raise ValueError("actual_minutes must not be negative.")
    completed_at = study_planner_store.utc_now_iso()
    updated = study_planner_store.update_block(
        owner_id, block_id,
        {"completion_status": "completed", "completed_at": completed_at, "actual_minutes": minutes},
    )
    _decrement_task_remaining_minutes(owner_id, block["task_id"], minutes)
    _maybe_complete_task(owner_id, block["task_id"])
    return updated


def _decrement_task_remaining_minutes(owner_id: str, task_id: str, minutes: int) -> None:
    """Roll a completed block's actual_minutes off its parent task's remaining_minutes, floored
    at 0 (a block that ran long must never push remaining_minutes negative)."""
    task = study_planner_store.get_task(owner_id, task_id)
    if not task:
        return
    new_remaining = max(0, int(task["remaining_minutes"]) - int(minutes))
    study_planner_store.update_task(owner_id, task_id, {"remaining_minutes": new_remaining})


def _maybe_complete_task(owner_id: str, task_id: str) -> None:
    """Task lifecycle: an active task is marked completed once every one of its study blocks has
    completion_status == 'completed'. Never touches the scheduler or any other planner flow --
    purely a status flip layered on top of it. A task with no blocks yet is never auto-completed,
    and a task already completed/otherwise not active is left alone."""
    task = study_planner_store.get_task(owner_id, task_id)
    if not task or task["status"] != "active":
        return
    blocks = study_planner_store.list_blocks(owner_id, task_id)
    if blocks and all(block["completion_status"] == "completed" for block in blocks):
        study_planner_store.update_task(owner_id, task_id, {"status": "completed"})


def skip_block(owner_id: str, block_id: str) -> dict:
    """Mark a study block skipped -- its minutes never count as studied."""
    block = study_planner_store.get_block(owner_id, block_id)
    if not block:
        raise ValueError("Study block not found.")
    if block["completion_status"] == "completed":
        raise ValueError("Cannot skip an already-completed study block.")
    return study_planner_store.update_block(
        owner_id, block_id,
        {"completion_status": "skipped", "completed_at": study_planner_store.utc_now_iso()},
    )


def update_block_actual_minutes(owner_id: str, block_id: str, actual_minutes: int) -> dict:
    """Record/adjust actual_minutes on a block without changing its completion state -- e.g.
    logging time spent so far, or correcting the figure before completion. Once a block is
    completed its actual_minutes is locked (that figure already rolled into the task's remaining
    minutes, and editing it here would silently drift the two out of sync)."""
    actual_minutes = int(actual_minutes)
    if actual_minutes < 0:
        raise ValueError("actual_minutes must not be negative.")
    block = study_planner_store.get_block(owner_id, block_id)
    if not block:
        raise ValueError("Study block not found.")
    if block["completion_status"] == "completed":
        raise ValueError("Cannot modify actual_minutes on a completed study block.")
    return study_planner_store.update_block(owner_id, block_id, {"actual_minutes": actual_minutes})


def get_task_progress(owner_id: str, task_id: str) -> dict:
    """Read-only rollup for one task's task card: minutes completed vs. minutes actually
    scheduled (the sum of its own blocks' planned_minutes, not the task's original estimate --
    that estimate may not be fully schedulable). Never touches scheduling."""
    task = study_planner_store.get_task(owner_id, task_id)
    if not task:
        raise ValueError("Study task not found.")
    blocks = study_planner_store.list_blocks(owner_id, task_id)
    planned_minutes = sum(int(block["planned_minutes"]) for block in blocks)
    completed_minutes = sum(
        int(block["actual_minutes"] if block["actual_minutes"] is not None else block["planned_minutes"])
        for block in blocks if block["completion_status"] == "completed"
    )
    completed_minutes = min(completed_minutes, planned_minutes) if planned_minutes > 0 else completed_minutes
    progress_percent = (
        min(100.0, round(completed_minutes / planned_minutes * 100, 2)) if planned_minutes > 0 else 0.0
    )
    return {
        "task_id": task_id, "status": task["status"],
        "planned_minutes": planned_minutes, "completed_minutes": completed_minutes,
        "progress_percent": progress_percent,
    }
