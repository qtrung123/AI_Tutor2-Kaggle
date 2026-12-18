"""Quiz generation routes: load a saved quiz, generate a new one, and regenerate an existing one.

Quiz attempt routes (progress, submit, explain, history) and the Quiz Library stay separate.
"""
import threading
import time
from typing import Literal, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from backend.api.deps import require_current_user
from backend.flashcard_quiz_service import QUIZ_CUSTOM_MAX_QUESTIONS, QUIZ_CUSTOM_MIN_QUESTIONS, usable_flashcards
from backend.model_registry import generation_model_label, prepare_generation_model, resolve_generation_model
from backend.quiz_attempt_service import load_quiz_with_attempt
from backend.quiz_common import QUIZ_BALANCED_LEVEL
from backend.quiz_service import QuizGenerationError, generate_quiz
from config import QUIZ_DEFAULT_GENERATION_MODEL

router = APIRouter()
# Regenerate is a separate router only so main.py can include it at its original position (after the
# quiz attempt routes), keeping the app's route registration order unchanged.
regenerate_router = APIRouter()

CREATE_FLASHCARDS_FIRST = ("Create Flashcards first with {model}: a quiz is built from the flashcards {model} "
                           "generated for this document and its text.")
# None = AI Auto (the quiz decides its TOTAL from the material); a number is a custom TOTAL of question
# activities across every type (a matching activity counts once).
QuestionCount = Optional[int]
QUESTION_COUNT_FIELD = Field(default=None, ge=QUIZ_CUSTOM_MIN_QUESTIONS, le=QUIZ_CUSTOM_MAX_QUESTIONS)


# ---- Generation tracking -------------------------------------------------------------------------
# Quiz generation is one synchronous request that can run for minutes (a lazily-pulled model, its load,
# then up to quiz_units.QUIZ_TOTAL_DEADLINE_S of generation). On Kaggle/Colab it passes through
# Cloudflare (Worker + quick tunnel), which ends a proxied request after ~100 s with HTTP 524, and nginx
# (600 s). This route keeps running after the proxy gives up and saves the quiz, so the browser must not
# read the lost response as a failure: each Create Quiz click sends a client_request_id, the outcome is
# recorded here under it, and the frontend polls GET /api/quiz/generation/{id} when the response is lost.
# A POST repeating an id never starts a second generation: it gets the recorded result (or 409 while it
# runs). In-process memory is shared by every request because the app runs one uvicorn worker
# (deployment/start_kaggle.sh); outcomes are kept for GENERATION_TRACKING_TTL_S after they finish.
GENERATION_TRACKING_TTL_S = 3600
GENERATION_IN_PROGRESS = "quiz_generation_in_progress"
_generation_lock = threading.Lock()
_generations: dict[tuple[str, str], dict] = {}


def _prune_generations(now: float) -> None:
    expired = [key for key, entry in _generations.items()
               if entry.get("finished_at") is not None and now - entry["finished_at"] > GENERATION_TRACKING_TTL_S]
    for key in expired:
        del _generations[key]


def _claim_generation(owner_id: str, client_request_id: str) -> Optional[dict]:
    """Record a new running generation and return None, or return a copy of the existing record."""
    now = time.time()
    with _generation_lock:
        _prune_generations(now)
        existing = _generations.get((owner_id, client_request_id))
        if existing is not None:
            return dict(existing)
        _generations[(owner_id, client_request_id)] = {"status": "running", "started_at": now, "finished_at": None}
        return None


def _finish_generation(owner_id: str, client_request_id: str, **outcome) -> None:
    with _generation_lock:
        entry = _generations.setdefault((owner_id, client_request_id), {"started_at": time.time()})
        entry.update(outcome, finished_at=time.time())


def _generation_record(owner_id: str, client_request_id: str) -> Optional[dict]:
    with _generation_lock:
        _prune_generations(time.time())
        entry = _generations.get((owner_id, client_request_id))
        return dict(entry) if entry is not None else None


def _require_flashcards(owner_id: str, document_id: str, model_id: str) -> None:
    """A new quiz needs flashcards the quiz's own model generated for the document; another model's
    flashcards never count, and none are generated here. An unknown model is a 400, as before."""
    try:
        resolve_generation_model(model_id)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    if not usable_flashcards(owner_id, document_id, model_id):
        raise HTTPException(status_code=409, detail=CREATE_FLASHCARDS_FIRST.format(model=generation_model_label(model_id)))


class QuizGenerateRequest(BaseModel):
    """Request body for POST /api/quiz/generate."""
    document_id: str
    # A quiz always covers the whole document.
    assessment_scope: str = Field(default="document", pattern="^document$")
    # Accepted from older pages only, then ignored: every learner quiz is written at the one balanced
    # easy-to-medium level with an automatic question count (see LEARNER_QUIZ_LEVEL below).
    difficulty: Optional[str] = Field(default=None, pattern="^(easy|medium|difficult)$")
    question_count: QuestionCount = QUESTION_COUNT_FIELD
    model_id: Optional[str] = None
    quiz_name: str = Field(min_length=1, max_length=200)
    # The live frontend always sends true: an explicit Generate/Create Quiz click must always
    # create a new quiz artifact, never silently reuse an older compatible one (see
    # backend/quiz_service._generate_quiz's cache-hit branch). Defaults False only so any other,
    # non-generation caller of this same route keeps the old reuse-if-compatible behavior.
    regenerate: bool = False
    # One id per Create Quiz click (see the generation tracking below): lets the frontend recover the
    # outcome when a proxy drops the long response, and makes a repeated POST never generate twice.
    client_request_id: Optional[str] = Field(default=None, min_length=8, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")


class QuizRegenerateRequest(BaseModel):
    """Request body for POST /api/quiz/{document_id}/regenerate."""
    # Accepted (an older quiz's own difficulty) and ignored, like question_count: see LEARNER_QUIZ_LEVEL.
    difficulty: Optional[str] = Field(default=None, pattern="^(easy|medium|difficult)$")
    model_id: Optional[str] = None
    # A quiz always covers the whole document.
    assessment_scope: str = Field(default="document", pattern="^document$")
    question_count: QuestionCount = QUESTION_COUNT_FIELD
    # Omitted or blank keeps the quiz's existing name; regeneration must never
    # silently rename a quiz the user already gave a custom name.
    quiz_name: Optional[str] = Field(default=None, max_length=200)


class QuizQuestion(BaseModel):
    """One normalized quiz question returned to the frontend."""
    id: int
    question: str
    options: list[str]
    correct_answer: str
    question_type: Literal["single_choice", "true_false", "multi_select", "fill_blank", "multi_blank", "matching"] = "single_choice"
    correct_answers: list[str] = Field(default_factory=list)
    # multi_blank only: each blank's answer and accepted answers, the word bank and its distractors.
    blanks: Optional[list[dict]] = None
    distractors: Optional[list[str]] = None
    word_bank: Optional[list[str]] = None
    answer_modes: Optional[list[str]] = None
    topic_id: str
    topic_name: str = ""
    concept_id: str = ""
    concept_name: str = ""
    source_subtopic_ids: list[str] = Field(default_factory=list)
    concept_origin: str = ""
    concept_plan_id: str = ""
    assessment_capacity: int = 0
    difficulty: str
    explanation: str
    source_chunk_ids: list[str]


class QuizGenerateResponse(BaseModel):
    """Response body returned by POST /api/quiz/generate."""
    document_id: str
    quiz_id: Optional[str] = None
    document_hash: Optional[str] = None
    title: Optional[str] = None
    question_count: int
    # requested_count is the user's TARGET; actual_count is what was really returned. status is
    # "complete" when they match and "partial" when fewer valid questions than requested exist.
    requested_count: Optional[int] = None
    actual_count: Optional[int] = None
    status: Optional[str] = None
    difficulty: str
    topic_id: str
    topic_name: Optional[str] = None
    assessment_scope: str = "document"
    assessment_plan: dict = Field(default_factory=dict)
    # The model that actually generated this quiz: {"model_id", "name", "quantization"}.
    generation_model: Optional[dict] = None
    created_at: str
    questions: list[QuizQuestion]


@router.get("/api/quiz/{document_id}")
def quiz_detail(
    document_id: str, topic_id: str, difficulty: str = "easy", quiz_id: Optional[str] = None,
    current_user: dict = Depends(require_current_user),
) -> dict:
    """Load a saved quiz and its latest attempt for one document.

    With `quiz_id`, loads exactly that quiz artifact (never a different one, even if a newer,
    "more compatible" quiz exists at the same document/topic/difficulty) -- required now that
    several quizzes can share that slot. Without it, falls back to the slot's most recently
    generated quiz (used only by flows that have no specific quiz_id to give, e.g. the create form's
    "saved" hint).
    """
    try:
        return load_quiz_with_attempt(document_id, difficulty, topic_id, current_user["id"], quiz_id=quiz_id)
    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Could not load quiz. Original error: {error}",
        ) from error


@router.post("/api/quiz/generate", response_model=QuizGenerateResponse)
def quiz_generate(request: QuizGenerateRequest, current_user: dict = Depends(require_current_user)) -> QuizGenerateResponse:
    """
    Generate one grounded quiz (multiple choice, multi_blank and matching) from one indexed
    document and its flashcards (409 when it has none).

    The real quiz-RAG logic lives in backend.quiz_service.generate_quiz(). This
    route validates the API-level request and translates service errors into
    HTTP errors.
    """
    if not request.document_id.strip():
        raise HTTPException(status_code=400, detail="document_id is required.")

    quiz_name = request.quiz_name.strip()
    if not quiz_name:
        raise HTTPException(status_code=400, detail="quiz_name must not be empty or whitespace-only.")

    _require_flashcards(current_user["id"], request.document_id, request.model_id or QUIZ_DEFAULT_GENERATION_MODEL)
    owner_id, client_request_id = current_user["id"], request.client_request_id
    if not client_request_id:
        return _generate_quiz_response(request, current_user, quiz_name)
    existing = _claim_generation(owner_id, client_request_id)
    if existing is not None:   # a repeated POST: never a second generation
        if existing["status"] == "completed":
            return QuizGenerateResponse(**existing["result"])
        if existing["status"] == "failed":
            raise HTTPException(status_code=existing["status_code"], detail=existing["detail"])
        raise HTTPException(status_code=409, detail={
            "code": GENERATION_IN_PROGRESS, "message": "This quiz is still being generated."})
    try:
        response = _generate_quiz_response(request, current_user, quiz_name)
    except HTTPException as error:
        _finish_generation(owner_id, client_request_id, status="failed",
                           status_code=error.status_code, detail=error.detail)
        raise
    except BaseException as error:
        _finish_generation(owner_id, client_request_id, status="failed", status_code=500,
                           detail=f"Assessment Agent failed to generate the quiz. Original error: {error}")
        raise
    _finish_generation(owner_id, client_request_id, status="completed", result=response.model_dump())
    return response


@router.get("/api/quiz/generation/{client_request_id}")
def quiz_generation_status(client_request_id: str, current_user: dict = Depends(require_current_user)) -> dict:
    """Outcome of the Create Quiz request sent with this client_request_id (only the caller's own).

    "running" while it generates, "completed" with the same body the POST returns, "failed" with the
    POST's error status and detail, or "unknown" (never seen, expired, or lost in a server restart).
    """
    entry = _generation_record(current_user["id"], client_request_id)
    if entry is None:
        return {"client_request_id": client_request_id, "status": "unknown"}
    status = {"client_request_id": client_request_id, "status": entry["status"]}
    if entry["status"] == "completed":
        status["quiz"] = entry["result"]
    elif entry["status"] == "failed":
        status.update(status_code=entry["status_code"], detail=entry["detail"])
    return status


# Every quiz a learner creates or regenerates: the balanced easy-to-medium level shared by Qwen and
# Gemma, with an automatic question count (None = AI Auto). A difficulty or question_count sent by an
# older page is ignored. The admin model benchmark keeps its own fixed difficulty and count.
LEARNER_QUIZ_LEVEL = QUIZ_BALANCED_LEVEL
LEARNER_QUESTION_COUNT = None


def _generate_quiz_response(request: QuizGenerateRequest, current_user: dict, quiz_name: str) -> QuizGenerateResponse:
    """The generation itself, unchanged: service errors become HTTP errors."""
    try:
        print(
            f"[quiz-api] document_id={request.document_id}, "
            f"assessment_scope={request.assessment_scope}, difficulty={LEARNER_QUIZ_LEVEL}"
        )
        quiz_model_id = request.model_id or QUIZ_DEFAULT_GENERATION_MODEL
        # Kaggle only pulls the default (Qwen) at startup; every other model is lazy, so make sure
        # the selected model is actually in the Ollama cache before generation ever touches it.
        # Never falls back to another model: a failed pull raises and this request fails.
        prepare_generation_model(quiz_model_id)
        result = generate_quiz(
            document_id=request.document_id,
            difficulty=LEARNER_QUIZ_LEVEL,
            assessment_scope=request.assessment_scope,
            question_count=LEARNER_QUESTION_COUNT,
            owner_id=current_user["id"],
            model_id=resolve_generation_model(quiz_model_id),
            flashcard_model_id=quiz_model_id,   # only this model's flashcards
            quiz_name=quiz_name,
            regenerate=request.regenerate,
        )
        return QuizGenerateResponse(**result)
    except QuizGenerationError as error:
        raise HTTPException(status_code=422, detail=error.detail) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=(
                "Assessment Agent failed to generate the quiz. Please check that Ollama is running, "
                "the configured model is available, and the selected document has indexed chunks. "
                f"Original error: {error}"
            ),
        ) from error


@regenerate_router.post("/api/quiz/{document_id}/regenerate", response_model=QuizGenerateResponse)
def quiz_regenerate(document_id: str, request: QuizRegenerateRequest, current_user: dict = Depends(require_current_user)) -> QuizGenerateResponse:
    """
    Intentionally replace a saved quiz for one document.

    Attempts for that document are reset after a successful regeneration so
    old answers are not shown against a new question set.
    """
    quiz_model_id = getattr(request, "model_id", None) or QUIZ_DEFAULT_GENERATION_MODEL
    _require_flashcards(current_user["id"], document_id, quiz_model_id)
    try:
        prepare_generation_model(quiz_model_id)
        result = generate_quiz(
            document_id=document_id,
            difficulty=LEARNER_QUIZ_LEVEL,
            assessment_scope=request.assessment_scope,
            question_count=LEARNER_QUESTION_COUNT,
            regenerate=True,
            owner_id=current_user["id"],
            model_id=resolve_generation_model(quiz_model_id),
            flashcard_model_id=quiz_model_id,   # only this model's flashcards
            quiz_name=(request.quiz_name or "").strip() or None,
        )
        return QuizGenerateResponse(**result)
    except QuizGenerationError as error:
        raise HTTPException(status_code=422, detail=error.detail) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Could not regenerate quiz. Original error: {error}",
        ) from error
