"""Shared FastAPI auth dependencies for the API routers."""
from fastapi import Depends, HTTPException, Request

from backend.auth_store import get_user_for_session, is_admin_email
from config import AUTH_COOKIE_NAME


def require_current_user(request: Request) -> dict:
    user = get_user_for_session(request.cookies.get(AUTH_COOKIE_NAME))
    if not user:
        raise HTTPException(status_code=401, detail="Authentication required.")
    return user


def require_admin_user(current_user: dict = Depends(require_current_user)) -> dict:
    if not is_admin_email(current_user["email"]):
        raise HTTPException(status_code=403, detail="Admin access required.")
    return current_user


def model_scope(model_id: str | None) -> str | None:
    """Validate the `model_id` of a model-scoped read: a registered public model id, or None when
    absent (every model). An unknown id is a 400, never silently "every model"."""
    from fastapi import HTTPException

    from backend.model_registry import view_model_id

    try:
        return view_model_id(model_id)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
