"""Shared text-safety helpers for learner-facing generated text (Quiz and Flashcards)."""
import re


def _clean_inline_text(value: str) -> str:
    """Collapse model/newline artifacts while keeping code-like text readable."""
    return re.sub(r"\s+", " ", str(value or "")).strip()


_FORBIDDEN_FINAL_PHRASES = ("evidence angle", "selected concept", "source-backed")
_RAW_MESSAGE_HEADER = re.compile(
    r"(?:^|\s)(?:from|to|cc|bcc|subject|date|reply-to|message-id)\s*:\s*\S+",
    flags=re.IGNORECASE,
)
_RAW_EMAIL = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", flags=re.IGNORECASE)
