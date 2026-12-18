"""Quiz definitions shared by generation, attempts and the model benchmark.

Holds the supported difficulty set and the indexed-document lookup that every Quiz entry point
validates against. Kept separate from backend/quiz_service.py (generation) and
backend/quiz_attempt_service.py (attempt lifecycle) so neither service imports the other.
"""
from backend.auth_store import LEGACY_USER_ID
from backend.indexed_document_store import list_indexed_documents as load_owned_documents


# The difficulty values a quiz is STORED with (its slot; the quizzes table CHECKs them). Quizzes saved
# before the balanced strategy keep their own value, and the admin benchmark still names one.
QUIZ_DIFFICULTIES = {"easy", "medium", "difficult"}

# The one generation level learners get, shared by every model: a balanced easy-to-medium mix (see
# prompts/quiz/single_choice_difficulty_balanced.txt). It is not a stored value: a balanced quiz is
# saved in the "medium" slot and marked with QUIZ_GENERATION_STRATEGY in its assessment_plan.
QUIZ_BALANCED_LEVEL = "balanced"
QUIZ_GENERATION_STRATEGY = "balanced_easy_medium"
QUIZ_BALANCED_STORED_DIFFICULTY = "medium"
QUIZ_GENERATION_LEVELS = QUIZ_DIFFICULTIES | {QUIZ_BALANCED_LEVEL}


def stored_difficulty(level: str) -> str:
    """The difficulty a quiz generated at `level` is saved with (always one of QUIZ_DIFFICULTIES)."""
    return QUIZ_BALANCED_STORED_DIFFICULTY if level == QUIZ_BALANCED_LEVEL else level


def _load_indexed_files(owner_id: str) -> dict:
    return {document["document_id"]: document for document in load_owned_documents(owner_id)}


def list_indexed_documents(owner_id: str = LEGACY_USER_ID) -> list[dict]:
    """
    Return documents available for quiz generation.

    The hash is included internally so generated quizzes can remember which
    exact uploaded file version they belong to.
    """
    indexed_files = _load_indexed_files(owner_id)
    return [
        {
            "id": file_name,
            "title": file_name,
            "chunks": int(info.get("chunks", 0)),
            "hash": str(info.get("hash", "")),
        }
        for file_name, info in indexed_files.items()
    ]


def _document_lookup(owner_id: str) -> dict[str, dict]:
    return {document["id"]: document for document in list_indexed_documents(owner_id)}
