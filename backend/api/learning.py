"""Learning routes: the Overview dashboard."""
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException

from backend import study_progress, subject_store
from backend.api.deps import model_scope, require_current_user
from backend.quiz_service import build_learning_dashboard
from backend.subject_grouping import group_documents_into_subjects

router = APIRouter()


@router.get("/api/dashboard")
def learning_dashboard(current_user: dict = Depends(require_current_user), model_id: Optional[str] = None) -> dict:
    """Return the real project state used by the Overview. Adds a subject-grouped
    view of the existing "materials" rows for the Overview's subject cards -- a pure, read-only
    aggregation; build_learning_dashboard's own quiz computation is untouched -- plus the
    user's persisted subjects ("user_subjects") and each material's subject_id.

    With `model_id` (the selected model), the quiz figures are that model's only; documents and
    subjects are shared by every model."""
    model_id = model_scope(model_id)
    try:
        dashboard = build_learning_dashboard(current_user["id"], model_id)
        dashboard["subjects"] = group_documents_into_subjects(dashboard.get("materials") or [])
        # The user's own subjects (Home's My Subjects) and each material's subject (None = Unassigned).
        dashboard["user_subjects"] = subject_store.list_subjects(current_user["id"])
        subject_of = subject_store.subject_ids_by_document(current_user["id"])
        for material in dashboard.get("materials") or []:
            material["subject_id"] = subject_of.get(material["document_id"])
        # Current quiz performance: latest completed quiz per assessed document (unassessed ones left out).
        dashboard["metrics"]["current_quiz_performance"] = study_progress.current_quiz_performance(
            study_progress.latest_quiz_percentages(
                current_user["id"], [row["document_id"] for row in dashboard.get("materials") or []], model_id,
            )
        )
        return dashboard
    except Exception as error:
        raise HTTPException(status_code=500, detail=f"Could not load dashboard: {error}") from error
