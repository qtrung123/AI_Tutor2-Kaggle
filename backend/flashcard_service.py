"""Grounded one-call flashcard generation over existing owner-scoped topic chunks."""

import re

from backend.llm_backend import ChatOllama

from backend import summary_service
from backend.document_retrieval import get_topic_chunks
from backend.flashcard_store import get_compatible_flashcards, save_flashcards
from backend.indexed_document_store import get_indexed_document
from backend.llm_json import parse_json_object
from backend.model_registry import resolve_generation_model
from backend.prompt_loader import load_prompt, render_prompt
# Generic (non-document-specific) text-quality helpers shared with the Quiz pipeline.
from backend.text_safety import _clean_inline_text, _reject_unsafe_final_text
from config import (
    DEFAULT_GENERATION_MODEL, FLASHCARD_GENERATION_RETRY_LIMIT, FLASHCARD_MAX_CARDS_PER_TOPIC, GENERATION_KEEP_ALIVE,
)

# v2: fixes the English-front/Vietnamese-back bilingual bug, the whitespace-corruption bug, and
# adds language-aware generation -- bumped so any pre-existing v1 cache (including malformed
# cards) is never reused; see FLASHCARD_LANGUAGES / generate_flashcards.
# v3: contiguous de-duplicated topic evidence; one-fact cards; administrative-only topics get no cards;
# unsupported numbers, multi-question fronts, overlong backs and repeated questions are rejected.
# v2 sets are not reused.
FLASHCARD_VERSION = "grounded_flashcards_v3"
MAX_CHARS_PER_CHUNK = 1400
# A back longer than this is a multi-fact answer, not one recall item.
FLASHCARD_MAX_BACK_WORDS = 60
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
# Administrative-only detection is deliberately conservative: a topic is skipped only when, after its own
# heading lines and clearly administrative lines are removed, at most this many words remain. Any sentence
# of subject matter keeps the topic, however short, so no knowledge is dropped on a guess.
ADMINISTRATIVE_MAX_CONTENT_WORDS = 3
_ADMINISTRATIVE_LINE = re.compile(
    r"https?://|\bwww\.|[\w.+-]+@[\w-]+\.\w|©|\bcopyright\b|\ball rights reserved\b|\blicen[cs]e[ds]?\b"
    r"|\bterms of (?:use|service)\b|\bcreative commons\b|\bcit(?:e|ing)\b[^.\n]*\bmaterials?\b"
    r"|^\s*(?:instructors?|lecturers?|professors?|authors?|teaching assistants?|prepared by|presented by)\s*[:\-]",
    re.IGNORECASE,
)
_DATE_ONLY_LINE = re.compile(
    r"^\s*(?:(?:spring|summer|fall|autumn|winter|semester|term|jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may"
    r"|june?|july?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?\s+)?(?:\d{1,2},?\s+)?"
    r"(?:19|20)\d{2}\s*$",
    re.IGNORECASE,
)
_INSTITUTION_WORD = re.compile(r"\b(?:university|institute|college|academy|school of|department of|faculty of)\b",
                               re.IGNORECASE)
_CONTENT_WORD = re.compile(r"[^\W\d_]{2,}")


def _line_key(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", str(text).casefold()).split())


def _is_administrative_line(line: str) -> bool:
    """URLs, e-mail, copyright/licence/citation text, people labels, date-only lines, and short
    institution-name lines. Generic markers only; nothing document-specific."""
    if _ADMINISTRATIVE_LINE.search(line) or _DATE_ONLY_LINE.match(line):
        return True
    return bool(_INSTITUTION_WORD.search(line)) and len(line.split()) <= 8


def _is_administrative_only(topic: dict, chunks: list[dict]) -> bool:
    """Whether a topic's evidence holds no subject matter at all (a title block, a licence or citation
    page): it has at least one clearly administrative line, and at most ADMINISTRATIVE_MAX_CONTENT_WORDS
    words remain outside its heading lines and administrative lines. Short text without any administrative
    marker ("TCP is reliable.") is subject matter. When in doubt it returns False, so the topic gets cards."""
    headings = {_line_key(topic.get("name") or "")} | {
        _line_key(item.get("name") or "") for item in topic.get("subtopics") or []}
    content_words, administrative_lines = 0, 0
    for chunk in chunks:
        for line in str(chunk.get("content") or "").splitlines():
            if not line.strip() or _line_key(line) in headings:
                continue
            if _is_administrative_line(line):
                administrative_lines += 1
                continue
            content_words += len(_CONTENT_WORD.findall(line))
            if content_words > ADMINISTRATIVE_MAX_CONTENT_WORDS:
                return False
    return administrative_lines > 0
FLASHCARD_LANGUAGES = {"auto", "english", "vietnamese"}
DEFAULT_FLASHCARD_LANGUAGE = "auto"

# Per-attempt sampling options: temperature/repeat_penalty escalate on retry so a model that hit a
# repeat-limit abort (or produced malformed JSON) gets a less repetitive decode next time, instead
# of retrying with the exact settings that just failed. The selected model itself never changes.
_GENERATION_ATTEMPT_OPTIONS = (
    {"temperature": 0.1, "repeat_penalty": 1.2},
    {"temperature": 0.3, "repeat_penalty": 1.4},
    {"temperature": 0.4, "repeat_penalty": 1.5},
)


def _generation_kwargs(attempt_index: int) -> dict:
    return _GENERATION_ATTEMPT_OPTIONS[min(attempt_index, len(_GENERATION_ATTEMPT_OPTIONS) - 1)]


# Without an explicit num_ctx Ollama loads the model with a 4096-token window, smaller than a
# normal lecture's evidence prompt plus its JSON reply: the prompt is truncated (instructions lost)
# or the reply is cut off mid-JSON. Context tiers reuse the Quiz (16384) and Summary (32768) sizes
# so switching features does not force extra model reloads.
_NUM_CTX_TIERS = (16384, 32768)
_CHARS_PER_TOKEN_ESTIMATE = 2  # conservative: mixed English/Vietnamese PDF text measures ~2.2
_OUTPUT_TOKENS_PER_CARD_ESTIMATE = 90


def _num_ctx_for(prompt: str, topic_count: int) -> int:
    needed = len(prompt) // _CHARS_PER_TOKEN_ESTIMATE + topic_count * FLASHCARD_MAX_CARDS_PER_TOPIC * _OUTPUT_TOKENS_PER_CARD_ESTIMATE
    return next((tier for tier in _NUM_CTX_TIERS if needed <= tier), _NUM_CTX_TIERS[-1])


def _chunk_id(chunk: dict) -> str:
    metadata = chunk.get("metadata") or {}
    return str(metadata.get("chunk_id") or metadata.get("chunk") or "")


def _chunk_refs(evidence_groups: list[tuple[dict, list[dict]]]) -> dict[str, str]:
    """Short prompt aliases (C1, C2, ...) for chunk IDs. Real IDs are 64-hex-char hashes that cost
    ~40 output tokens per citation and that a quantized model often mangles, which silently drops
    otherwise valid cards for missing provenance."""
    refs: dict[str, str] = {}
    for _topic, chunks in evidence_groups:
        for chunk in chunks:
            refs.setdefault(_chunk_id(chunk), f"C{len(refs) + 1}")
    return refs


def _topic_evidence(document_id: str, topic: dict, owner_id: str) -> list[dict]:
    """A schema topic's complete boundary text, once and in source order, with pieces labeled by the
    subtopic they belong to (the same evidence Summary uses). Quiz's membership seeds would repeat the
    CHUNK_OVERLAP text, which invites duplicate cards, and drop topic-level text in chunks that also touch
    a subtopic. Pieces keep their canonical chunk_id, so source_chunk_ids are unchanged. A legacy topic
    without a boundary still reads its primary topic_id chunks."""
    if not isinstance(topic.get("boundary"), dict):
        return get_topic_chunks(document_id, str(topic["topic_id"]), owner_id)
    return summary_service._summary_topic_evidence(document_id, topic, owner_id)


def _numbers_supported(text: str, evidence_text: str) -> bool:
    """Every number in a card side must appear in its topic's evidence; a quantized model otherwise
    invents counts, sizes and results. Language-independent, so it also holds for translated cards."""
    return all(number in evidence_text for number in _NUMBER.findall(text or ""))


class FlashcardGenerationError(ValueError):
    """Structured flashcard-generation failure.

    `str(error)` stays the precise technical message (existing callers/tests match on it, e.g. a
    missing topic_id), but it is never sent to the client as-is: backend/api/flashcards.py catches this type
    and responds with `SAFE_MESSAGE` instead, keeping `technical_message` (and `reason`) for
    logs/debugging only.
    """

    SAFE_MESSAGE = "Couldn't generate flashcards with the selected model. Please try again or switch models."

    def __init__(self, technical_message: str, *, reason: str = "generation_failed"):
        super().__init__(technical_message)
        self.reason = reason
        self.technical_message = technical_message
        self.safe_message = self.SAFE_MESSAGE

# Vietnamese-specific letters/diacritics that never appear in plain English text -- a
# conservative, generic (non-document-specific) language signal used to catch a card whose Front
# and Back were written in different languages (the reported translation-pair bug) and to keep a
# generated set in one consistent study language.
_VIETNAMESE_CHARS = re.compile(r"[ăâđêôơưĂÂĐÊÔƠƯẠ-ỹ]")
_MIN_WORDS_FOR_LANGUAGE_SIGNAL = 3

_URL_LIKE = re.compile(r"^[a-z][a-z0-9+.-]*://|^www\.", re.IGNORECASE)
_IDENTIFIER_SIGNAL = re.compile(r"[0-9_]|[a-z][A-Z]")
_MIN_CORRUPTION_LENGTH = 24


def _looks_vietnamese(text: str) -> bool:
    return bool(_VIETNAMESE_CHARS.search(text or ""))


def _side_language(text: str) -> str | None:
    """Best-effort language signal for one card side; None when too short to judge -- a short
    technical term/acronym answer (FIFO, HAL, eCos) carries no language signal and must never be
    penalized."""
    if len((text or "").split()) < _MIN_WORDS_FOR_LANGUAGE_SIGNAL:
        return None
    return "vietnamese" if _looks_vietnamese(text) else "english"


def _card_language(front: str, back: str) -> str | None:
    return _side_language(front) or _side_language(back)


def _is_language_consistent_card(front: str, back: str) -> bool:
    """A card whose Front and Back read as different languages is invalid -- e.g. an English
    Front with a Vietnamese Back that is really just its translation (the reported bilingual
    bug). Short sides are exempt via _side_language's word-count floor."""
    front_language, back_language = _side_language(front), _side_language(back)
    return not (front_language and back_language and front_language != back_language)


def _keep_majority_language(cards: list[dict]) -> list[dict]:
    """Auto mode: infer the set's one canonical language from the majority of cards that carry a
    language signal, then drop any card whose detected language disagrees -- a generated set
    must never mix languages between cards. A card with no signal (e.g. purely technical-term
    content) is always kept."""
    languages = [_card_language(card["front"], card["back"]) for card in cards]
    votes: dict[str, int] = {}
    for language in languages:
        if language:
            votes[language] = votes.get(language, 0) + 1
    if not votes:
        return cards
    majority = max(votes, key=votes.get)
    return [card for card, language in zip(cards, languages) if not language or language == majority]


def _looks_corrupted_no_whitespace(text: str) -> bool:
    """Generic guard against a long natural-language string whose inter-word whitespace was lost
    in transit (the reported flashcard whitespace-corruption bug) -- never fires on short terms,
    acronyms, identifiers, URLs, or code-like tokens (digits, underscores, camelCase, ALL-CAPS).
    Detects the symptom generically; never attempts to reconstruct the missing spaces."""
    stripped = (text or "").strip()
    if len(stripped) < _MIN_CORRUPTION_LENGTH or re.search(r"\s", stripped):
        return False
    if _URL_LIKE.match(stripped) or _IDENTIFIER_SIGNAL.search(stripped):
        return False
    return not stripped.isupper()


def _is_well_formed_card_text(front: str, back: str) -> bool:
    """Structural/quality guard applied before persistence. Never repairs text -- a failing card
    is dropped (and the whole set retried once), not patched."""
    if not front or not back:
        return False
    if " ".join(front.lower().split()) == " ".join(back.lower().split()):
        return False  # Back must not be a no-op restatement of Front
    if front.count("?") > 1 or len(back.split()) > FLASHCARD_MAX_BACK_WORDS:
        return False  # one card, one fact: no double question, no multi-fact answer
    if _looks_corrupted_no_whitespace(front) or _looks_corrupted_no_whitespace(back):
        return False
    try:
        _reject_unsafe_final_text(front, field="Front")
        _reject_unsafe_final_text(back, field="Back")
    except ValueError:
        return False
    return True


_LANGUAGE_PROMPTS = {
    "english": "flashcards/language_english.txt",
    "vietnamese": "flashcards/language_vietnamese.txt",
    "auto": "flashcards/language_auto.txt",
}


def _prompt(document_id: str, evidence_groups: list[tuple[dict, list[dict]]], language: str,
            chunk_refs: dict[str, str] | None = None) -> str:
    chunk_refs = chunk_refs or {}
    blocks = []
    for topic, chunks in evidence_groups:
        evidence = []
        for chunk in chunks:
            metadata = chunk.get("metadata") or {}
            chunk_id = chunk_refs.get(_chunk_id(chunk), _chunk_id(chunk))
            evidence.append(
                f"[chunk_id={chunk_id} subtopic_id={metadata.get('subtopic_id') or 'TOPIC_LEVEL'}]\n"
                f"{str(chunk.get('content') or '').strip()[:MAX_CHARS_PER_CHUNK]}"
            )
        blocks.append(
            f"TOPIC_ID: {topic['topic_id']}\nTOPIC_NAME: {topic.get('name') or topic['topic_id']}\n"
            f"EVIDENCE:\n{'\n\n'.join(evidence)}\nEND_TOPIC"
        )
    return render_prompt(
        "flashcards/card_generation.txt",
        bilingual_instructions=load_prompt("flashcards/bilingual_evidence.txt"),
        language_instructions=load_prompt(_LANGUAGE_PROMPTS[language]),
        max_cards_per_topic=FLASHCARD_MAX_CARDS_PER_TOPIC,
        document_id=document_id,
        topic_blocks="\n".join(blocks),
    )


def _bind_topic_groups(raw_topics, groups: list[tuple[dict, list[dict]]]) -> dict[str, dict]:
    """Map the reply's topic groups to the requested topics by topic_id; fall back to position only
    when no group carries a requested topic_id and the counts match. One missing or extra group no
    longer discards the cards of every other topic."""
    if not isinstance(raw_topics, list):
        return {}
    requested = [str(topic["topic_id"]) for topic, _chunks in groups]
    by_id: dict[str, dict] = {}
    for raw_group in raw_topics:
        if isinstance(raw_group, dict) and str(raw_group.get("topic_id") or "") in requested:
            by_id.setdefault(str(raw_group["topic_id"]), raw_group)
    if not by_id and len(raw_topics) == len(requested):
        by_id = {topic_id: group for topic_id, group in zip(requested, raw_topics) if isinstance(group, dict)}
    return by_id


def _question_key(front: str) -> str:
    """A front normalized for duplicate detection: the same question asked twice (even with a different
    answer, or other punctuation/case) is one card."""
    return " ".join(re.sub(r"[^\w\s]", " ", front.casefold()).split())


def _topic_cards(topic: dict, chunks: list[dict], raw_group: dict | None, ref_to_chunk_id: dict[str, str],
                 language: str, seen: set[str], rejected: dict[str, int]) -> list[dict]:
    """Validate one topic's raw cards; rejections are only counted."""
    if not isinstance(raw_group, dict) or not isinstance(raw_group.get("cards"), list):
        rejected["missing_group"] += 1
        return []
    subtopics = {str(item["subtopic_id"]): item for item in topic.get("subtopics") or [] if item.get("subtopic_id")}
    chunk_ids = {_chunk_id(chunk) for chunk in chunks}
    evidence_text = "\n".join(str(chunk.get("content") or "") for chunk in chunks)
    cards = []
    for raw in raw_group["cards"][:FLASHCARD_MAX_CARDS_PER_TOPIC]:
        if not isinstance(raw, dict):
            rejected["malformed"] += 1
            continue
        front = _clean_inline_text(raw.get("front") or "")
        back = _clean_inline_text(raw.get("back") or "")
        # Accept the prompt alias (C3) or a real chunk ID, but only if it belongs to this topic.
        cited = (ref_to_chunk_id.get(str(value).strip(), str(value).strip()) for value in raw.get("source_chunk_ids") or [])
        source_ids = list(dict.fromkeys(value for value in cited if value in chunk_ids))
        subtopic_id = str(raw.get("subtopic_id") or "").strip() or None
        if not source_ids or (subtopic_id and subtopic_id not in subtopics):
            rejected["provenance"] += 1
            continue
        if not _is_well_formed_card_text(front, back) or not _is_language_consistent_card(front, back):
            rejected["quality"] += 1
            continue
        if not (_numbers_supported(front, evidence_text) and _numbers_supported(back, evidence_text)):
            rejected["unsupported_number"] += 1
            continue
        if language != "auto":
            observed = _card_language(front, back)
            if observed and observed != language:
                rejected["language"] += 1
                continue
        duplicate_key = _question_key(front)
        if duplicate_key in seen:
            rejected["duplicate"] += 1
            continue
        seen.add(duplicate_key)
        cards.append({
            "topic_id": str(topic["topic_id"]), "topic_name": str(topic.get("name") or topic["topic_id"]),
            "subtopic_id": subtopic_id,
            "subtopic_name": str(subtopics[subtopic_id].get("name") or subtopic_id) if subtopic_id else None,
            "front": front, "back": back, "source_chunk_ids": source_ids,
        })
    return cards


def _topic_maps(document: dict) -> tuple[list[dict], dict[str, dict]]:
    topics = [topic for topic in document.get("topics") or [] if topic.get("topic_id")]
    return topics, {str(topic["topic_id"]): topic for topic in topics}


def generate_flashcards(owner_id: str, document_id: str, topic_ids: list[str] | None = None,
                        model_id: str | None = None, language: str | None = None, cache_only: bool = False,
                        regenerate: bool = False) -> dict:
    document = get_indexed_document(owner_id, document_id)
    if not document:
        raise ValueError("Document not found.")
    topics, topic_by_id = _topic_maps(document)
    selected_ids = list(dict.fromkeys(str(value) for value in (topic_ids or [topic["topic_id"] for topic in topics])))
    if not selected_ids or any(topic_id not in topic_by_id for topic_id in selected_ids):
        raise ValueError("One or more selected topics are not part of this document.")
    # Restore backend-authoritative document order regardless of query/model ordering.
    selected = [topic for topic in topics if str(topic["topic_id"]) in set(selected_ids)]
    selected_ids = [str(topic["topic_id"]) for topic in selected]
    public_model = model_id or DEFAULT_GENERATION_MODEL
    runtime_model = resolve_generation_model(public_model)
    requested_language = str(language or DEFAULT_FLASHCARD_LANGUAGE).strip().lower()
    if requested_language not in FLASHCARD_LANGUAGES:
        raise ValueError("language must be one of auto, english, or vietnamese.")
    identity = {
        "owner_id": owner_id, "document_id": document_id, "document_hash": document.get("hash") or "",
        "topic_schema_version": int(document.get("topic_schema_version") or 0),
        "flashcard_version": FLASHCARD_VERSION, "model_id": public_model,
        "runtime_model": runtime_model, "topic_ids": selected_ids,
        "flashcard_language": requested_language,
    }
    if not regenerate:
        cached = get_compatible_flashcards(identity)
        if cached:
            return {**cached, **identity, "cache_hit": True, "llm_calls": 0}
        if cache_only:
            # The screen only asks "do these cards exist?": answer without generating anything.
            return {"status": "not_generated", "document_id": document_id, "model_id": public_model,
                    "language": requested_language, "cards": [], "cache_hit": False, "llm_calls": 0}

    # Boundary evidence, not primary topic_id chunks: a schema topic is kept at ingest when its boundary
    # overlaps indexed text, but map_chunks gives each chunk only one primary topic_id, so a short topic
    # can own no chunk of its own (see _topic_evidence).
    groups = [(topic, _topic_evidence(document_id, topic, owner_id)) for topic in selected]
    if any(not chunks for _, chunks in groups):
        raise ValueError("One or more selected topics have no indexed evidence.")
    # Administrative-only topics (title block, licence page) are not sent to the model and need no cards;
    # every other selected topic, however short, must still get at least one card.
    administrative = {str(topic["topic_id"]) for topic, chunks in groups if _is_administrative_only(topic, chunks)}
    if len(administrative) == len(groups):
        raise ValueError("The selected topics contain no study content for flashcards.")

    llm_calls = 0
    cards: list[dict] = []
    cards_by_topic: dict[str, list[dict]] = {}
    seen: set[str] = set()
    pending = [(topic, chunks) for topic, chunks in groups if str(topic["topic_id"]) not in administrative]
    missing_topic_ids: list[str] = [topic_id for topic_id in selected_ids if topic_id not in administrative]
    generation_errors: list[str] = []
    retry_limit = max(1, FLASHCARD_GENERATION_RETRY_LIMIT)
    chunk_refs = _chunk_refs(groups)
    ref_to_chunk_id = {ref: chunk_id for chunk_id, ref in chunk_refs.items()}
    # A bounded retry (never infinite -- see FLASHCARD_GENERATION_RETRY_LIMIT) covers a selected
    # topic left with zero valid cards after quality/language filtering, a malformed/truncated JSON
    # reply, and a raised runtime error from the model call itself (e.g. Ollama's "token repeat
    # limit reached" abort). Valid cards are kept between attempts and a retry asks only for the
    # topics still missing, so it is a targeted fill rather than a full regeneration. None of these
    # ever falls back to another model -- only sampling options change, see _generation_kwargs.
    for attempt_index in range(retry_limit):
        if not pending:
            break
        llm_calls += 1
        prompt = _prompt(document_id, pending, requested_language, chunk_refs)
        num_ctx = _num_ctx_for(prompt, len(pending))
        try:
            response = ChatOllama(
                model=runtime_model, format="json", num_ctx=num_ctx, keep_alive=GENERATION_KEEP_ALIVE,
                **_generation_kwargs(attempt_index),
            ).invoke(prompt)
            raw_topics = parse_json_object(response.content, "Flashcard").get("topics")
        except Exception as error:  # malformed output or a raised model/runtime failure
            generation_errors.append(f"attempt {attempt_index + 1}: {error}")
            print(f"[flashcards] generation attempt {attempt_index + 1} failed: {error}")
            continue
        raw_by_topic = _bind_topic_groups(raw_topics, pending)
        if not raw_by_topic:
            generation_errors.append(f"attempt {attempt_index + 1}: model returned an unexpected topic structure")
            print(f"[flashcards] generation attempt {attempt_index + 1} returned an unexpected topic structure")
            continue

        rejected = dict.fromkeys(("missing_group", "malformed", "provenance", "quality", "unsupported_number",
                                  "language", "duplicate"), 0)
        for topic, chunks in pending:
            topic_id = str(topic["topic_id"])
            cards_by_topic[topic_id] = cards_by_topic.get(topic_id, []) + _topic_cards(
                topic, chunks, raw_by_topic.get(topic_id), ref_to_chunk_id, requested_language, seen, rejected,
            )
        candidate_cards = [card for topic_id in selected_ids for card in cards_by_topic.get(topic_id, [])]
        if requested_language == "auto" and candidate_cards:
            kept_cards = _keep_majority_language(candidate_cards)
            rejected["language"] += len(candidate_cards) - len(kept_cards)
            candidate_cards = kept_cards
            cards_by_topic = {}
            for card in candidate_cards:
                cards_by_topic.setdefault(card["topic_id"], []).append(card)

        # Never persist a set missing an entire selected topic (e.g. 13 generated cards
        # collapsing to 1-3 after language/quality filtering) -- every selected topic must have
        # at least one valid card, not an arbitrary fixed count per topic -- except an administrative-only
        # topic, which was never requested. An empty card list for any other topic is a miss and is retried.
        requested_count = len(pending)
        missing_topic_ids = [topic_id for topic_id in selected_ids
                             if not cards_by_topic.get(topic_id) and topic_id not in administrative]
        pending = [(topic, chunks) for topic, chunks in groups if str(topic["topic_id"]) in missing_topic_ids]
        metadata = dict(getattr(response, "response_metadata", {}) or {})
        print(
            f"[flashcards] attempt={attempt_index + 1} topics_requested={requested_count} num_ctx={num_ctx} "
            f"prompt_tokens={metadata.get('prompt_eval_count')} output_tokens={metadata.get('eval_count')} "
            f"done_reason={metadata.get('done_reason')} "
            f"kept={ {topic_id: len(cards_by_topic.get(topic_id, [])) for topic_id in selected_ids} } "
            f"rejected={rejected} missing={missing_topic_ids} administrative_skipped={sorted(administrative)}"
        )
        if candidate_cards and not missing_topic_ids:
            cards = candidate_cards

    if not cards:
        message = (
            "Flashcard generation could not produce at least one valid card for every selected "
            f"topic after {llm_calls} attempt(s); missing topic_id(s): "
            f"{', '.join(missing_topic_ids) if missing_topic_ids else 'all'}."
        )
        if generation_errors:
            message += f" Errors: {'; '.join(generation_errors)}"
        raise FlashcardGenerationError(message, reason="no_valid_cards")
    saved = save_flashcards(identity, cards)
    return {**saved, **identity, "cache_hit": False, "llm_calls": llm_calls}


def authoritative_card_fields(owner_id: str, document_id: str, topic_id: str,
                              subtopic_id: str | None = None) -> dict:
    document = get_indexed_document(owner_id, document_id)
    if not document:
        raise ValueError("Document not found.")
    topic = next((item for item in document.get("topics") or [] if str(item.get("topic_id")) == topic_id), None)
    if not topic:
        raise ValueError("Topic not found.")
    subtopic = None
    if subtopic_id:
        subtopic = next((item for item in topic.get("subtopics") or [] if str(item.get("subtopic_id")) == subtopic_id), None)
        if not subtopic:
            raise ValueError("Subtopic not found.")
    return {"topic_id": topic_id, "topic_name": str(topic.get("name") or topic_id),
            "subtopic_id": subtopic_id, "subtopic_name": str(subtopic.get("name") or subtopic_id) if subtopic else None}
