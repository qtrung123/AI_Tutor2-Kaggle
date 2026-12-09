"""Document-based Flashcards: one coherent set of cards for the whole PDF, in as few LLM calls as possible.

The same approach as the document-based Summary (backend/summary_service.py), with the same text:
- the PDF's own text in source order (indexed chunks, overlap removed), running headers/footers dropped and
  words broken by the extraction repaired (backend/summary_document.py, backend/summary_noise.py);
- a document that fits one part (SUMMARY_PART_CHARS) is read by ONE call; a longer one is cut into
  consecutive parts, one call each, and each part asks for its share of the cards, so later sections are
  never truncated away or crowded out by the beginning;
- the model replies in plain text ("Q: ..." / "A: ..."), not JSON: a cut-off reply loses only its last card;
- a part whose reply is unusable is retried once with other sampling options (no regeneration loops).

Every card is validated before saving (one question, a concise answer, numbers and wording found in the
text, no duplicates or near-duplicates, one language). Cards are then labeled, without any LLM call, with
the piece of topic evidence that shares most words with them: its schema topic/subtopic (for the Study Cards
topic filter, topic-scoped quizzes and manual cards) and its chunk_id (provenance). Topics are never used to
choose or generate the cards.
"""

import math
import re
import time

from backend.llm_backend import ChatOllama

from backend.assessment_planner import resolve_topic_evidence
from backend.document_retrieval import get_document_chunks
from backend.flashcard_store import get_compatible_flashcards, save_flashcards
from backend.indexed_document_store import get_indexed_document
from backend.model_registry import resolve_generation_model
from backend.prompt_loader import load_prompt, render_prompt
from backend.summary_document import _inline, document_pages, repair_broken_words, split_text
from backend.summary_noise import drop_repeated_page_edge_lines
from backend.summary_service import SUMMARY_NUM_CTX, SUMMARY_PART_CHARS
# Generic (non-document-specific) text-quality helpers shared with the Quiz pipeline.
from backend.text_safety import _FORBIDDEN_FINAL_PHRASES, _RAW_EMAIL, _RAW_MESSAGE_HEADER, _clean_inline_text
from config import DEFAULT_GENERATION_MODEL, GENERATION_KEEP_ALIVE

# v4: one document-based set (plain-text Q/A reply, Summary's text pipeline). Topic-based v3 sets are
# still served (PREVIOUS_FLASHCARD_VERSIONS) until the learner regenerates, so saved cards, favorites and
# edits stay visible.
FLASHCARD_VERSION = "document_flashcards_v4"
PREVIOUS_FLASHCARD_VERSIONS = ("grounded_flashcards_v3",)
ACCEPTED_FLASHCARD_VERSIONS = (FLASHCARD_VERSION, *PREVIOUS_FLASHCARD_VERSIONS)
# The cache identity's topic_ids of a document-based set (the column predates document-based cards).
DOCUMENT_SCOPE = ["document"]
DOCUMENT_TOPIC_ID = "document"

# Card count: about one card per CHARS_PER_CARD of text, MIN_CARDS..MAX_CARDS for a normal lecture; a very
# short text gets fewer (it cannot support ten good cards). A target, never a condition of success.
MIN_CARDS, MAX_CARDS = 10, 20
CHARS_PER_CARD = 1500
SHORT_TEXT_CHARS_PER_CARD = 400
# A part may return a few cards more than asked before the rest are dropped.
EXTRA_CARDS_ALLOWED = 2
FLASHCARD_OUTPUT_TOKENS = 3072
# Context windows shared with Chat/Quiz (16384) and Summary (32768): switching features never forces a
# model reload just for a different num_ctx.
_NUM_CTX_TIERS = (16384, SUMMARY_NUM_CTX)
_CHARS_PER_TOKEN_ESTIMATE = 2   # conservative: mixed English/Vietnamese PDF text measures ~2.2
# Same as Summary: greedy first; the one retry changes the sampling, since the same greedy decoding tends
# to fail the same way. A high repeat_penalty is avoided: it pushes the model off exact technical terms.
_ATTEMPT_OPTIONS = ({"temperature": 0}, {"temperature": 0.3, "repeat_penalty": 1.15})
# Earlier questions named in a later part's prompt, so it does not ask them again.
MAX_EARLIER_QUESTIONS_CHARS = 1500

FLASHCARD_MAX_FRONT_WORDS = 40
FLASHCARD_MAX_BACK_WORDS = 70
MIN_FRONT_WORDS = 2   # "Define recursion." is a complete question
# Share of an answer's meaningful words that must occur in the document (paraphrase allowed, invention not).
# Answers with fewer meaningful words than MIN_GROUNDING_WORDS are too short to judge this way.
MIN_BACK_WORD_SUPPORT = 0.5
MIN_GROUNDING_WORDS = 3
# Words are compared by their first STEM_CHARS letters: "doubles"/"doubling", "copied"/"copies".
STEM_CHARS = 5
# A repeated answer: a substantial answer (at least this many content tokens) with the same words.
MIN_DUPLICATE_BACK_TOKENS = 6
# A card is labeled with a chunk only when they share at least this many meaningful words.
MIN_ATTRIBUTION_WORDS = 2

_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
_WORD = re.compile(r"[^\W\d_]{4,}")
_TOKEN = re.compile(r"\w+")
_URL = re.compile(r"https?://|\bwww\.", re.IGNORECASE)
_STOPWORDS = frozenset(
    "a an the of to in on at by for from with and or as is are was were be been it its this that these those "
    "what which who whom how why when where does do did can could would should will shall may might must "
    "than then there their they them into about between under over each every any some all one two".split())
# A question that does not name its own subject only makes sense next to the slide it came from.
_VAGUE_FRONT = re.compile(
    r"\b(?:the above|(?:this|that|the following|the previous|the next) (?:slide|page|section|chapter|figure|table|"
    r"diagram|lecture|document|text|example|code|topic)|in (?:this|the) (?:lecture|document|text|slides?))\b"
    r"|^\s*(?:define|explain|describe)\s+(?:it|this|that|these|those|them)\W*$",
    re.IGNORECASE)

# One reply line: a "## section" heading, or a question/answer line. Tolerates "**Q:**", "Q1:", "Question:",
# "Front:", bullets and numbering, which a small model sometimes adds. Only a colon ends a label, so an
# answer's own list items ("a) ...", "A. ...") stay part of the answer.
_HEADING_LINE = re.compile(r"^\s{0,3}#{1,6}\s+\S")
_FIELD_LINE = re.compile(
    r"^\s*(?:[-*•]\s+|\d{1,2}[.)]\s+)?(?:\*\*)?(q|question|front|a|answer|back)\s*\d{0,2}\s*:\s*(?:\*\*)?\s*(.*)$",
    re.IGNORECASE)
_QUESTION_LABELS = {"q", "question", "front"}

FLASHCARD_LANGUAGES = {"auto", "english", "vietnamese"}
DEFAULT_FLASHCARD_LANGUAGE = "auto"
_LANGUAGE_PROMPTS = {
    "english": "flashcards/language_english.txt",
    "vietnamese": "flashcards/language_vietnamese.txt",
    "auto": "flashcards/language_auto.txt",
}

_REJECTION_REASONS = ("empty", "too_long", "multiple_questions", "vague", "restates_front", "unsafe", "corrupted",
                      "language", "unsupported_number", "ungrounded", "duplicate", "over_limit")


class FlashcardGenerationError(ValueError):
    """Structured flashcard-generation failure.

    `str(error)` stays the precise technical message, but it is never sent to the client as-is:
    backend/api/flashcards.py catches this type and responds with `SAFE_MESSAGE` instead, keeping
    `technical_message` (and `reason`) for logs/debugging only.
    """

    SAFE_MESSAGE = "Couldn't generate flashcards with the selected model. Please try again or switch models."

    def __init__(self, technical_message: str, *, reason: str = "generation_failed"):
        super().__init__(technical_message)
        self.reason = reason
        self.technical_message = technical_message
        self.safe_message = self.SAFE_MESSAGE


# ---- Language checks -------------------------------------------------------------------------------

# Vietnamese-specific letters/diacritics that never appear in plain English text: a conservative, generic
# language signal used to catch a card whose Front and Back were written in different languages (a
# translation pair) and to keep a generated set in one study language.
_VIETNAMESE_CHARS = re.compile(r"[ăâđêôơưĂÂĐÊÔƠƯẠ-ỹ]")
_MIN_WORDS_FOR_LANGUAGE_SIGNAL = 3
# Without one of these, a side with no Vietnamese letters is a formula or a list of terms ("Heap sort, merge
# sort", "O(n log n) time"), which a Vietnamese answer may well be: it carries no language signal.
_ENGLISH_FUNCTION_WORDS = frozenset(
    "the a an is are was were be of to in on for with by and or not it its this that these which what how why "
    "when where who does do can than as at from".split())

_URL_LIKE = re.compile(r"^[a-z][a-z0-9+.-]*://|^www\.", re.IGNORECASE)
_IDENTIFIER_SIGNAL = re.compile(r"[0-9_]|[a-z][A-Z]")
_MIN_CORRUPTION_LENGTH = 24


def _looks_vietnamese(text: str) -> bool:
    return bool(_VIETNAMESE_CHARS.search(text or ""))


def _side_language(text: str) -> str | None:
    """Best-effort language of one card side; None when too short to judge (a technical term or acronym
    answer such as FIFO carries no language signal and is never penalized)."""
    words = (text or "").split()
    if len(words) < _MIN_WORDS_FOR_LANGUAGE_SIGNAL:
        return None
    if _looks_vietnamese(text):
        return "vietnamese"
    return "english" if any(word.strip(".,;:!?()\"'").casefold() in _ENGLISH_FUNCTION_WORDS for word in words) else None


def _card_language(front: str, back: str) -> str | None:
    return _side_language(front) or _side_language(back)


def _is_language_consistent_card(front: str, back: str) -> bool:
    """A card whose Front and Back read as different languages (a translation pair) is invalid."""
    front_language, back_language = _side_language(front), _side_language(back)
    return not (front_language and back_language and front_language != back_language)


def _keep_majority_language(cards: list[dict]) -> list[dict]:
    """Auto mode: the set keeps the language most of its cards are written in; a card without a language
    signal is always kept. A generated set never mixes languages between cards."""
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
    """A long natural-language string whose inter-word whitespace was lost; never fires on short terms,
    acronyms, identifiers, URLs or code-like tokens. Detects the symptom only; never repairs it."""
    stripped = (text or "").strip()
    if len(stripped) < _MIN_CORRUPTION_LENGTH or re.search(r"\s", stripped):
        return False
    if _URL_LIKE.match(stripped) or _IDENTIFIER_SIGNAL.search(stripped):
        return False
    return not stripped.isupper()


# ---- Document text and prompt -----------------------------------------------------------------------

def _document_text(chunks: list[dict]) -> tuple[str, dict]:
    """The text the Summary reads: pages in source order, running headers/footers removed, broken words
    repaired. Returns (text, cleaning metrics)."""
    pages, removed_lines = drop_repeated_page_edge_lines(document_pages(chunks))
    text, repaired_words = repair_broken_words("\n\n".join(page_text.strip() for _page, page_text in pages if page_text.strip()))
    return text, {"page_noise_lines_removed": removed_lines, "broken_words_repaired": repaired_words}


def card_target(chars: int) -> int:
    """How many cards the whole document asks for."""
    if chars < MIN_CARDS * SHORT_TEXT_CHARS_PER_CARD:
        return max(2, chars // SHORT_TEXT_CHARS_PER_CARD)
    return max(MIN_CARDS, min(MAX_CARDS, round(chars / CHARS_PER_CARD)))


def part_targets(parts: list[str]) -> list[int]:
    """Each part's share of the document's cards, by its length: the end of a long document gets as many
    cards per page as its beginning."""
    total_chars = sum(map(len, parts)) or 1
    total = card_target(total_chars)
    return [max(2, round(total * len(part) / total_chars)) for part in parts]


def _card_count_text(target: int) -> tuple[int, str]:
    """(fewest acceptable cards, the count named in the prompt)."""
    low = max(1, target - target // 3)
    return low, (f"{low} to {target}" if low < target else str(target))


def _earlier_questions_note(fronts: list[str]) -> str:
    """Tells a later part which questions earlier parts already asked (the latest ones first when not all fit)."""
    chosen, size = [], 0
    for front in reversed(fronts):
        if size + len(front) + 3 > MAX_EARLIER_QUESTIONS_CHARS:
            break
        chosen.append(front)
        size += len(front) + 3
    if not chosen:
        return ""
    return (" Questions already asked about earlier parts (do not ask them again, in any wording): "
            + " | ".join(reversed(chosen)) + ".")


def _prompt(document_id: str, text: str, part: int, parts: int, target: int, language: str,
            earlier_fronts: list[str] | None = None) -> str:
    if parts == 1:
        scope = "It is the complete document."
    else:
        scope = (f"It is part {part} of {parts} of one document; the other parts get their own cards, so write "
                 "cards only about this text." + _earlier_questions_note(earlier_fronts or []))
    return render_prompt(
        "flashcards/card_generation.txt", scope=scope, card_count=_card_count_text(target)[1],
        bilingual_instructions=load_prompt("flashcards/bilingual_evidence.txt"),
        language_instructions=load_prompt(_LANGUAGE_PROMPTS[language]),
        document_id=document_id, text=text.strip(),
    )


def _num_ctx_for(prompt: str) -> int:
    needed = len(prompt) // _CHARS_PER_TOKEN_ESTIMATE + FLASHCARD_OUTPUT_TOKENS
    return next((tier for tier in _NUM_CTX_TIERS if needed <= tier), _NUM_CTX_TIERS[-1])


# ---- Reply parsing and card validation --------------------------------------------------------------

def parse_cards(reply: str) -> list[dict]:
    """[{"front", "back"}] in reply order. A question without an answer is dropped; text on the lines
    after a "Q:"/"A:" line continues that field; "## ..." headings and anything else outside a card are
    ignored. Nothing is invented for a missing side."""
    cards, current, field = [], None, None

    def finish():
        if current and current["front"] and current["back"]:
            cards.append({"front": _inline(current["front"]), "back": _inline(current["back"])})

    for line in str(reply or "").splitlines():
        if line.strip().startswith("```"):
            continue
        if _HEADING_LINE.match(line):
            finish()
            current, field = None, None
            continue
        match = _FIELD_LINE.match(line)
        if match:
            label, value = match.group(1).casefold(), match.group(2).strip()
            if label in _QUESTION_LABELS:
                finish()
                current, field = {"front": value, "back": ""}, "front"
            elif current is not None and not current["back"]:
                current["back"], field = value, "back"
            else:
                field = None   # an answer without a question, or a second answer: ignored
            continue
        if current is not None and field and line.strip():
            current[field] = f"{current[field]} {line.strip()}".strip()
    finish()
    return cards


def _key(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", str(text).casefold()).split())


def _tokens(text: str) -> set[str]:
    return {token.rstrip("s") or token for token in _TOKEN.findall(str(text).casefold()) if token not in _STOPWORDS}


def _stems(text: str) -> set[str]:
    """Content tokens by their stem: "append"/"appending", "copies"/"copied" match."""
    return {token[:STEM_CHARS] for token in _tokens(text)}


def _words(text: str) -> set[str]:
    """Meaningful words (4+ letters) by their stem (first STEM_CHARS letters)."""
    return {word.casefold()[:STEM_CHARS] for word in _WORD.findall(str(text or ""))}


def is_duplicate(card: dict, kept: list[dict]) -> bool:
    """The same question (differing only in case, punctuation, word order, plurals or small words), or a
    substantial answer another card already gives with the same words (other word forms and order allowed).
    Any meaningful word of difference keeps both cards: the worst case versus the amortized cost of append,
    search versus insert in a BST, or push versus pop with otherwise identical answers. A missed paraphrase
    costs one extra card; a wrong merge would lose a distinction the lecture teaches."""
    front_key, front_tokens, back_stems = _key(card["front"]), _tokens(card["front"]), _stems(card["back"])
    for other in kept:
        if front_key == _key(other["front"]) or (front_tokens and front_tokens == _tokens(other["front"])):
            return True
        if len(back_stems) >= MIN_DUPLICATE_BACK_TOKENS and back_stems == _stems(other["back"]):
            return True
    return False


def card_problem(front: str, back: str, part_text: str, document_words: set[str], language: str) -> str:
    """Why a card cannot be saved ("" = it can). Nothing is repaired: a failing card is dropped."""
    if not front or not back:
        return "empty"
    if len(front.split()) > FLASHCARD_MAX_FRONT_WORDS or len(back.split()) > FLASHCARD_MAX_BACK_WORDS:
        return "too_long"
    if front.count("?") > 1:
        return "multiple_questions"
    if len(front.split()) < MIN_FRONT_WORDS or _VAGUE_FRONT.search(front):
        return "vague"
    # The back repeats the front, or the question already contains its whole answer (whole words only).
    if _key(front) == _key(back) or (_key(back) and f" {_key(back)} " in f" {_key(front)} "):
        return "restates_front"
    for text in (front, back):
        lowered = text.casefold()
        if (any(phrase in lowered for phrase in _FORBIDDEN_FINAL_PHRASES) or _RAW_MESSAGE_HEADER.search(text)
                or _RAW_EMAIL.search(text) or _URL.search(text)):
            return "unsafe"
        if _looks_corrupted_no_whitespace(text):
            return "corrupted"
    if not _is_language_consistent_card(front, back):
        return "language"
    if language != "auto":
        observed = _card_language(front, back)
        if observed and observed != language:
            return "language"
    # Every number must occur in the text the model read: a small model otherwise invents counts and results.
    if any(number not in part_text for number in _NUMBER.findall(f"{front} {back}")):
        return "unsupported_number"
    used = _words(back)
    if len(used) >= MIN_GROUNDING_WORDS and len(used & document_words) < MIN_BACK_WORD_SUPPORT * len(used):
        return "ungrounded"
    return ""


# ---- Topic labels (no LLM) -------------------------------------------------------------------------

def label_index(chunks: list[dict], topics: list[dict], fallback_name: str) -> list[tuple[set[str], dict]]:
    """(words, card fields) pieces in document order. Each schema topic contributes its boundary-clipped
    evidence (the evidence Quiz reads), so a short topic that owns no chunk of its own still labels the
    cards about it; a legacy topic without a boundary contributes its primary chunks. A document without
    usable topics is labeled by its chunks, as the whole document."""
    index = []
    for topic in topics:
        topic_id = str(topic["topic_id"])
        pieces = resolve_topic_evidence(topic, chunks) if isinstance(topic.get("boundary"), dict) else [
            chunk for chunk in chunks if str((chunk.get("metadata") or {}).get("topic_id") or "") == topic_id]
        subtopics = {str(item["subtopic_id"]): item for item in topic.get("subtopics") or [] if item.get("subtopic_id")}
        for piece in pieces:
            metadata = piece.get("metadata") or {}
            # A clipped piece names the subtopic it lies in ("" = topic-level text), not the chunk's primary one.
            subtopic = subtopics.get(str(metadata["evidence_subtopic_id"] if "evidence_subtopic_id" in metadata
                                         else metadata.get("subtopic_id") or ""))
            index.append((_words(piece.get("content")), {
                "topic_id": topic_id, "topic_name": str(topic.get("name") or topic_id),
                "subtopic_id": str(subtopic["subtopic_id"]) if subtopic else None,
                "subtopic_name": str(subtopic.get("name") or subtopic["subtopic_id"]) if subtopic else None,
                "source_chunk_ids": [str(metadata["chunk_id"])] if metadata.get("chunk_id") else [],
            }))
    if not index:
        index = [(_words(chunk.get("content")), {
            "topic_id": DOCUMENT_TOPIC_ID, "topic_name": fallback_name, "subtopic_id": None, "subtopic_name": None,
            "source_chunk_ids": [str(chunk["metadata"]["chunk_id"])] if (chunk.get("metadata") or {}).get("chunk_id") else [],
        }) for chunk in chunks if str(chunk.get("content") or "").strip()]
    return index


def word_weights(index: list[tuple[set[str], dict]]) -> dict[str, float]:
    """How distinctive each word is across the pieces (inverse document frequency): a word every piece
    contains weighs 0, so a card is labeled by the terms that set its section apart, not by the long
    pieces that contain the most common words."""
    counts: dict[str, int] = {}
    for words, _fields in index:
        for word in words:
            counts[word] = counts.get(word, 0) + 1
    return {word: math.log((1 + len(index)) / (1 + count)) for word, count in counts.items()}


def attribute_card(card: dict, index: list[tuple[set[str], dict]], fallback_name: str,
                   weights: dict[str, float] | None = None) -> dict:
    """The topic/subtopic and chunk_id of the piece the card matches best: the highest weight of shared
    words, then the most shared words, then the earliest piece. A card sharing fewer than
    MIN_ATTRIBUTION_WORDS words with every piece belongs to the whole document."""
    weights = word_weights(index) if weights is None else weights
    card_words = _words(f"{card['front']} {card['back']}")
    best, best_score = None, (0.0, MIN_ATTRIBUTION_WORDS - 1)
    for words, fields in index:
        shared = card_words & words
        if len(shared) < MIN_ATTRIBUTION_WORDS:
            continue
        score = (sum(weights.get(word, 0.0) for word in shared), len(shared))
        if best is None or score > best_score:
            best, best_score = fields, score
    if best:
        return {**best, "source_chunk_ids": list(best["source_chunk_ids"])}
    return {"topic_id": DOCUMENT_TOPIC_ID, "topic_name": fallback_name, "subtopic_id": None, "subtopic_name": None,
            "source_chunk_ids": []}


# ---- Generation -------------------------------------------------------------------------------------

class _Generation:
    """The LLM calls of one flashcard set: one client per sampling option set, usage and rejection counts."""

    def __init__(self, runtime_model: str, document_id: str, language: str, document_words: set[str]):
        self.runtime_model, self.document_id, self.language = runtime_model, document_id, language
        self.document_words = document_words
        self.clients: dict[tuple[int, int], ChatOllama] = {}
        self.calls = self.retries = 0
        self.usage: dict = {}
        self.rejected = dict.fromkeys(_REJECTION_REASONS, 0)
        self.errors: list[str] = []

    def _client(self, attempt: int, num_ctx: int):
        if (attempt, num_ctx) not in self.clients:
            self.clients[attempt, num_ctx] = ChatOllama(
                model=self.runtime_model, num_ctx=num_ctx, num_predict=FLASHCARD_OUTPUT_TOKENS,
                keep_alive=GENERATION_KEEP_ALIVE, **_ATTEMPT_OPTIONS[attempt])
        return self.clients[attempt, num_ctx]

    def _valid_cards(self, raw_cards: list[dict], part_text: str, kept: list[dict], limit: int,
                     rejected: dict[str, int]) -> list[dict]:
        cards: list[dict] = []
        for raw in raw_cards:
            front, back = _clean_inline_text(raw.get("front")), _clean_inline_text(raw.get("back"))
            problem = card_problem(front, back, part_text, self.document_words, self.language)
            if not problem and is_duplicate({"front": front, "back": back}, kept + cards):
                problem = "duplicate"
            if not problem and len(cards) >= limit:
                problem = "over_limit"
            if problem:
                rejected[problem] += 1
                continue
            cards.append({"front": front, "back": back})
        return cards

    def part_cards(self, text: str, part: int, parts: int, target: int, kept: list[dict]) -> list[dict]:
        """Valid cards for one part. A second call is made only when the first raised, or left fewer than
        half the minimum card count; the better of the two replies is kept."""
        low, _count = _card_count_text(target)
        prompt = _prompt(self.document_id, text, part, parts, target, self.language, [card["front"] for card in kept])
        num_ctx = _num_ctx_for(prompt)
        best: list[dict] = []
        best_rejected: dict[str, int] = {}
        for attempt in range(len(_ATTEMPT_OPTIONS)):
            self.calls += 1
            self.retries += attempt > 0
            started, metadata, error, raw_cards = time.perf_counter(), {}, "", []
            rejected = dict.fromkeys(_REJECTION_REASONS, 0)
            try:
                response = self._client(attempt, num_ctx).invoke(prompt)
                metadata = dict(getattr(response, "response_metadata", {}) or {})
                for source, target_key in (("prompt_eval_count", "input_tokens"), ("eval_count", "output_tokens")):
                    if isinstance(metadata.get(source), (int, float)):
                        self.usage[target_key] = self.usage.get(target_key, 0) + metadata[source]
                raw_cards = parse_cards(response.content)
                if metadata.get("done_reason") == "length" and raw_cards:
                    raw_cards.pop()   # its answer may have been cut off
                cards = self._valid_cards(raw_cards, text, kept, target + EXTRA_CARDS_ALLOWED, rejected)
            except Exception as exception:   # a raised model/runtime failure, e.g. "token repeat limit reached"
                error, cards = str(exception) or type(exception).__name__, []
                self.errors.append(f"part {part} attempt {attempt + 1}: {error[:200]}")
            print(f"[flashcards] call={self.calls} part={part}/{parts} attempt={attempt + 1} target={target} "
                  f"prompt_chars={len(prompt)} num_ctx={num_ctx} parsed={len(raw_cards)} kept={len(cards)} "
                  f"rejected={ {key: value for key, value in rejected.items() if value} } "
                  f"done_reason={metadata.get('done_reason')} prompt_tokens={metadata.get('prompt_eval_count')} "
                  f"output_tokens={metadata.get('eval_count')} seconds={time.perf_counter() - started:.1f}"
                  + (f" error={error[:200]}" if error else ""))
            if len(cards) > len(best):
                best, best_rejected = cards, rejected
            if len(best) >= math.ceil(low / 2):
                break
        for reason, count in best_rejected.items():
            self.rejected[reason] += count
        return best


def _cache_identity(owner_id: str, document_id: str, document: dict, public_model: str, runtime_model: str,
                    language: str, version: str, topic_ids: list[str]) -> dict:
    return {
        "owner_id": owner_id, "document_id": document_id, "document_hash": document.get("hash") or "",
        "topic_schema_version": int(document.get("topic_schema_version") or 0),
        "flashcard_version": version, "model_id": public_model, "runtime_model": runtime_model,
        "topic_ids": topic_ids, "flashcard_language": language,
    }


def generate_flashcards(owner_id: str, document_id: str, topic_ids: list[str] | None = None,
                        model_id: str | None = None, language: str | None = None, cache_only: bool = False,
                        regenerate: bool = False) -> dict:
    """The document's flashcard set: a saved compatible set when there is one (no LLM call), otherwise a new
    document-based set. `topic_ids` only selects which saved topic-based (v3) set counts as compatible;
    new cards always cover the whole document."""
    total_started = time.perf_counter()
    document = get_indexed_document(owner_id, document_id)
    if not document:
        raise ValueError("Document not found.")
    topics = [topic for topic in document.get("topics") or [] if topic.get("topic_id")]
    topic_by_id = {str(topic["topic_id"]): topic for topic in topics}
    requested_topic_ids = list(dict.fromkeys(str(value) for value in topic_ids or []))
    if any(topic_id not in topic_by_id for topic_id in requested_topic_ids):
        raise ValueError("One or more selected topics are not part of this document.")
    public_model = model_id or DEFAULT_GENERATION_MODEL
    runtime_model = resolve_generation_model(public_model)
    requested_language = str(language or DEFAULT_FLASHCARD_LANGUAGE).strip().lower()
    if requested_language not in FLASHCARD_LANGUAGES:
        raise ValueError("language must be one of auto, english, or vietnamese.")
    identity = _cache_identity(owner_id, document_id, document, public_model, runtime_model, requested_language,
                               FLASHCARD_VERSION, DOCUMENT_SCOPE)
    if not regenerate:
        # A topic-based v3 set was saved for the selected topics in document order (all topics by default).
        legacy_topic_ids = [str(topic["topic_id"]) for topic in topics
                            if not requested_topic_ids or str(topic["topic_id"]) in requested_topic_ids]
        for lookup in (identity, *(_cache_identity(owner_id, document_id, document, public_model, runtime_model,
                                                    requested_language, version, legacy_topic_ids)
                                   for version in PREVIOUS_FLASHCARD_VERSIONS)):
            cached = get_compatible_flashcards(lookup)
            if cached:
                return {**cached, **lookup, "cache_hit": True, "llm_calls": 0}
        if cache_only:
            # The screen only asks "do these cards exist?": answer without generating anything.
            return {"status": "not_generated", "document_id": document_id, "model_id": public_model,
                    "language": requested_language, "cards": [], "cache_hit": False, "llm_calls": 0}

    retrieval_started = time.perf_counter()
    chunks = get_document_chunks(document_id, owner_id)
    text, cleaning = _document_text(chunks)
    if not text:
        raise ValueError("Document has no indexed text for flashcards.")
    parts = split_text(text, SUMMARY_PART_CHARS)
    targets = part_targets(parts)
    retrieval_ms = round((time.perf_counter() - retrieval_started) * 1000)

    generation = _Generation(runtime_model, document_id, requested_language, _words(text))
    generation_started = time.perf_counter()
    cards: list[dict] = []
    parts_without_cards = []
    for number, (part, target) in enumerate(zip(parts, targets), start=1):
        part_cards = generation.part_cards(part, number, len(parts), target, cards)
        if not part_cards:
            parts_without_cards.append(number)
        cards.extend(part_cards)
    if requested_language == "auto" and cards:
        kept = _keep_majority_language(cards)
        generation.rejected["language"] += len(cards) - len(kept)
        cards = kept
    generation_ms = round((time.perf_counter() - generation_started) * 1000)

    metrics = {"chunk_retrieval_ms": retrieval_ms, "generation_ms": generation_ms, "llm_calls": generation.calls,
               "llm_retries": generation.retries, "document_chars": len(text), "document_parts": len(parts),
               "card_target": sum(targets), "cards": len(cards), "parts_without_cards": parts_without_cards,
               "rejected": {key: value for key, value in generation.rejected.items() if value},
               **cleaning, "usage": generation.usage}
    if not cards:
        message = f"Flashcard generation produced no valid card after {generation.calls} call(s)."
        if generation.errors:
            message += f" Errors: {'; '.join(generation.errors)}"
        print(f"[flashcards] owner={owner_id} document={document_id} model={public_model} failed "
              + " ".join(f"{key}={value}" for key, value in metrics.items()))
        raise FlashcardGenerationError(message, reason="no_valid_cards")

    # The title the UI shows for a document is its file name (the document_id).
    fallback_name = str(document.get("title") or "").strip() or document_id
    index = label_index(chunks, topics, fallback_name)
    weights = word_weights(index)
    labeled = [{**card, **attribute_card(card, index, fallback_name, weights)} for card in cards]
    saved = save_flashcards(identity, labeled)
    metrics["total_ms"] = round((time.perf_counter() - total_started) * 1000)
    print(f"[flashcards] owner={owner_id} document={document_id} model={public_model} "
          + " ".join(f"{key}={value}" for key, value in metrics.items()))
    return {**saved, **identity, "cache_hit": False, "llm_calls": generation.calls, "metrics": metrics}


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
