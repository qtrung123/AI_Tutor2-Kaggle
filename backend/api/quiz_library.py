"""Quiz Library routes: per-document quiz statuses and permanent quiz deletion."""
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException

from backend.api.deps import model_scope, require_current_user
from backend.quiz_service import delete_quiz, list_quiz_statuses

router = APIRouter()


@router.get("/api/quizzes")
def quizzes(model_id: Optional[str] = None, current_user: dict = Depends(require_current_user)) -> list[dict]:
    """
    Return quiz generation and completion status for all indexed documents.

    The Practice page uses this to decide whether the primary action should be
    Generate Quiz, Start Quiz, or Review Quiz. `flashcard_count` is the selected model's (`model_id`,
    default: the quiz default model): what POST /api/quiz/generate requires for that model. With
    `model_id`, each document's `variants` are that model's quizzes only.
    """
    model_id = model_scope(model_id)
    try:
        return list_quiz_statuses(current_user["id"], model_id)
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Could not load quiz statuses. Original error: {error}",
        ) from error


@router.delete("/api/quizzes/{quiz_id}")
def quiz_delete(quiz_id: str, current_user: dict = Depends(require_current_user)) -> dict:
    """
    Permanently delete one quiz and its own attempts and answers.

    The source document is left untouched.
    """
    try:
        return delete_quiz(quiz_id, current_user["id"])
    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Could not delete quiz. Original error: {error}",
        ) from error
