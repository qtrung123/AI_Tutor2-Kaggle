"""Summary-only evidence cleanup: repeated page headers/footers and administrative-only topics/subtopics.

Generic markers only, nothing document-specific. The evidence that Quiz/Flashcards read is not touched:
summary_service applies these after building its own topic evidence.
"""
import re
from collections import defaultdict

# The administrative markers mirror flashcard_service (kept separate so Flashcards stay unchanged).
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
ADMINISTRATIVE_MAX_CONTENT_WORDS = 3
# A page-edge line counts as a running header/footer when it opens or closes at least this many pages.
MIN_REPEATED_PAGES = 3
MAX_PAGE_EDGE_LINE_WORDS = 12


def line_key(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", str(text).casefold()).split())


def is_administrative_line(line: str) -> bool:
    if _ADMINISTRATIVE_LINE.search(line) or _DATE_ONLY_LINE.match(line):
        return True
    return bool(_INSTITUTION_WORD.search(line)) and len(line.split()) <= 8


def is_administrative_only(heading_names, chunks: list[dict]) -> bool:
    """True when the evidence has at least one administrative line and at most
    ADMINISTRATIVE_MAX_CONTENT_WORDS words outside its heading lines and administrative lines
    (a title block, a licence or citation page, a footer). When in doubt: False (kept)."""
    headings = {line_key(name) for name in heading_names if name}
    content_words = administrative_lines = 0
    for chunk in chunks:
        for line in str(chunk.get("content") or "").splitlines():
            if not line.strip() or line_key(line) in headings:
                continue
            if is_administrative_line(line):
                administrative_lines += 1
                continue
            content_words += len(_CONTENT_WORD.findall(line))
            if content_words > ADMINISTRATIVE_MAX_CONTENT_WORDS:
                return False
    return administrative_lines > 0


def _edge_key(line: str) -> str:
    return re.sub(r"\d+", "#", line_key(line))


def drop_repeated_page_edge_lines(evidence: list[tuple[dict, list[dict]]]) -> tuple[list[tuple[dict, list[dict]]], int]:
    """Remove running headers/footers from the topics' evidence (all topics, source order).

    A line that opens or closes at least MIN_REPEATED_PAGES pages (digits ignored) is a running
    header/footer. Only its page-edge occurrences are touched: when its text varies only by a number
    (a page number, "3 Lecture 1: Introduction") every occurrence goes; when it is identical on every
    page (a repeated slide title or statement) the first occurrence is kept, so no text is lost.
    Returns (evidence, number of removed lines)."""
    pieces = [(topic_index, piece_index, piece) for topic_index, (_topic, chunks) in enumerate(evidence)
              for piece_index, piece in enumerate(chunks)]

    def position(item):
        metadata = item[2].get("metadata") or {}
        start = metadata.get("evidence_char_start", metadata.get("start_index", 0))
        return int(metadata.get("page", 0) or 0), int(start or 0)

    by_page: dict[int, list] = defaultdict(list)
    for item in pieces:
        by_page[position(item)[0]].append(item)
    edges = []   # (page, (topic_index, piece_index, line_index), key, raw)
    for page, items in by_page.items():
        items.sort(key=position)
        for item, pick in ((items[0], 0), (items[-1], -1)):
            lines = str(item[2].get("content") or "").splitlines()
            filled = [index for index, line in enumerate(lines) if line.strip()]
            if not filled:
                continue
            index = filled[pick]
            raw = lines[index].strip()
            if len(raw.split()) <= MAX_PAGE_EDGE_LINE_WORDS and _edge_key(raw):
                edges.append((page, (item[0], item[1], index), _edge_key(raw), raw))
    pages_by_key: dict[str, set] = defaultdict(set)
    variants: dict[str, set] = defaultdict(set)
    for page, _where, key, raw in edges:
        pages_by_key[key].add(page)
        variants[key].add(raw)
    repeated = {key for key, pages in pages_by_key.items() if len(pages) >= MIN_REPEATED_PAGES}
    drop, kept_once = set(), set()
    for _page, where, key, _raw in sorted(set(edges), key=lambda edge: (edge[0], edge[1])):
        if key not in repeated:
            continue
        if len(variants[key]) == 1 and key not in kept_once:
            kept_once.add(key)
            continue
        drop.add(where)
    if not drop:
        return evidence, 0
    cleaned = []
    for topic_index, (topic, chunks) in enumerate(evidence):
        kept = []
        for piece_index, piece in enumerate(chunks):
            lines = str(piece.get("content") or "").splitlines()
            text = "\n".join(line for line_index, line in enumerate(lines)
                             if (topic_index, piece_index, line_index) not in drop)
            if text.strip():
                kept.append({**piece, "content": text})
        cleaned.append((topic, kept))
    return cleaned, len(drop)
