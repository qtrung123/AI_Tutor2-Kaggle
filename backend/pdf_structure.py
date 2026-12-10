"""Heading-line detection used only to choose the PDF text extraction mode (backend.ingest.load_pdf_pages).

pypdf's plain extraction sometimes collapses a page's line structure. When plain text has no heading-like
lines, ingest re-reads the PDF in layout mode and keeps that text only if it is about as long and shows a
confident heading hierarchy. Nothing here builds topics, calls a model or stores metadata.
"""
import re
from dataclasses import dataclass

# A hierarchy at least this confident counts as reliable document structure.
HIGH_STRUCTURE_CONFIDENCE = 0.85
# A heading must govern at least this many characters to count as a meaningful section.
MIN_MEANINGFUL_SPAN = 120
# Numbered headings are the major level only if the first one starts within this fraction of the document;
# numbering that only begins near the end is a nested list (e.g. steps of a closing section).
MIN_STRUCTURED_COVERAGE = 0.5
# Consecutive lines that all look like headings (or carry consecutive line numbers) form a list, table or code
# listing rather than section structure.
MIN_LIST_RUN = 3
# Lowercase connector words that do not count against title case ("How to Solve an Algorithms Problem").
_MINOR_WORDS = frozenset(
    "a an and as at but by for from in into nor of on or per the to via vs with".split()
)
# Line-leading bullet glyphs: a bullet item is list content, never a section heading.
_BULLET_PREFIX = re.compile(r"^\s*[•●▪◦∗■□➢►▸‣⁃·–—]")
# Code or math inside a numbered line's title: assignment/comparison, comments, brackets, math relations, and a
# call with short arguments glued to its name ("f(n)", "get_at(i)", "O(1)"). A glued acronym or long phrase
# ("Time(SRT)", "Allocator(kernel memory allocator)") is PDF spacing loss, and "fork()" names a function.
_CODE_OR_MATH = re.compile(r"[=#;{}\[\]≈≤≥≠∈∉∑∏∫√→←⇒\\]|\w\((?![A-Z]{2,}\))[^()]{1,12}\)|//|::")
_LEADING_INTEGER = re.compile(r"^\s*(\d+)[.)]?\s+\S")
_LIST_ITEM_START = re.compile(r"^\s*(?:[•●▪◦∗■□➢►▸‣⁃·–—*-]|\d+[.)])\s*\S")

@dataclass(frozen=True)
class HeadingCandidate:
    name: str
    normalized: str
    page_index: int
    char_start: int
    level: int
    family: str = "unnumbered"
    number_path: tuple[int, ...] = ()
    document_offset: int = 0
    confidence: float = 0.0

_LABEL_RANK = {"part": 0, "chapter": 1, "unit": 1, "module": 2, "section": 3}

def _display_heading(value: str) -> str:
    """Repair common extraction joins without document-specific vocabulary."""
    value = re.sub(r"\s+", " ", str(value)).strip()
    value = re.sub(
        r"^(part|chapter|unit|module|section)\s*([0-9ivxlcdm]+)\s*([:.\-]?)\s*",
        lambda m: f"{m.group(1).title()} {m.group(2)}{m.group(3)} ", value,
        flags=re.IGNORECASE,
    )
    value = re.sub(r"([a-z]{2,})([A-Z])(?=[a-z])", r"\1 \2", value)
    value = re.sub(r"([A-Z]{2})([A-Z][a-z])", r"\1 \2", value)
    value = re.sub(r"(?i)([a-z]{5,})(of|and|the)(?=\s|[A-Z]|$)", r"\1 \2", value)
    return re.sub(r"\s+", " ", value).strip()

def normalize_heading(value: str) -> str:
    value = _display_heading(value)
    value = re.sub(r"^[\s#>*_-]+|[\s#>*_-]+$", "", value)
    value = re.sub(
        r"^(?:chapter|section|part|unit|module)\s+[\divxlcdm]+\s*[:.\-–—]?\s*",
        "", value, flags=re.IGNORECASE,
    )
    value = re.sub(r"^\d+(?:\.\d+)*[.)]?\s+", "", value)
    value = re.sub(r"[^\w\s]", " ", value, flags=re.UNICODE)
    return re.sub(r"\s+", " ", value).strip().casefold()

def _structure(line: str) -> tuple[str, tuple[int, ...], int]:
    text = _display_heading(line)
    labeled = re.match(
        r"^\s*(part|chapter|unit|module|section)\s*([0-9]+|[ivxlcdm]+)(?:\b|\s*[:.\-])",
        text, re.IGNORECASE,
    )
    if labeled:
        family, raw = labeled.group(1).lower(), labeled.group(2)
        return family, ((int(raw),) if raw.isdigit() else ()), _LABEL_RANK[family] + 1
    numbered = re.match(r"^\s*(\d+(?:\.\d+)*)[.)]?\s+", text)
    if numbered:
        path = tuple(int(part) for part in numbered.group(1).split("."))
        return "dotted", path, len(path)
    return "unnumbered", (), 1

def _is_numbered_title(text: str) -> bool:
    """A numbered heading's title starts with a letter and holds no code or math: this rejects code-listing
    line numbers ("10 (a, b) = pairs[k]"), numeric table rows ("1000 1 ≈ 10") and numbered equations."""
    numbered = re.match(r"^\s*\d+(?:\.\d+)*[.)]?\s+(.*)$", text)
    title = numbered.group(1).strip() if numbered else ""
    return bool(title) and title[0].isalpha() and not _CODE_OR_MATH.search(title)


def _looks_like_heading(line: str) -> bool:
    text = _display_heading(line)
    words = text.split()
    if not text or len(text) > 120 or len(words) > 14:
        return False
    if re.fullmatch(r"(?:page\s*)?\d+(?:\s*(?:of|/)\s*\d+)?", text, re.IGNORECASE):
        return False
    if _BULLET_PREFIX.match(text):
        return False
    family = _structure(text)[0]
    if family != "unnumbered":
        return family != "dotted" or _is_numbered_title(text)
    if any(len(word) > 32 for word in words):
        return False
    letters = [character for character in text if character.isalpha()]
    if len(words) >= 2 and letters and text.upper() == text and len(letters) >= 4:
        return True
    # Lowercase connectors ("to", "an", "of") do not count against title case.
    significant = [word for word in words if word.casefold() not in _MINOR_WORDS]
    title_words = sum(word[:1].isupper() for word in significant if word[:1].isalpha())
    return 2 <= len(words) <= 10 and title_words >= max(2, len(significant) - 1) and not text.endswith((".", ";", ","))


def _is_single_word_heading(line: str, previous: str, following: str) -> bool:
    """A lone capitalized word is a heading only with structural evidence around it: the next line opens a
    list item, or it stands between a finished sentence (or the page start) and a new capitalized sentence."""
    text = _display_heading(line)
    if not re.fullmatch(r"[^\W\d_]{4,}", text) or not text[0].isupper() or not following:
        return False
    if _LIST_ITEM_START.match(following):
        return True
    return ((not previous or previous.rstrip().endswith((".", "!", "?", ":")))
            and following[:1].isupper() and len(following.split()) >= 4)


def _consecutive_runs(kinds: list[str | None]) -> set[int]:
    """Indexes inside runs of at least MIN_LIST_RUN consecutive lines of the same non-None kind. A list or
    table column repeats one kind of line; a heading followed by a numbered item is not a list."""
    members, start = set(), 0
    for index in range(1, len(kinds) + 1):
        if index < len(kinds) and kinds[index] is not None and kinds[index] == kinds[start]:
            continue
        if kinds[start] is not None and index - start >= MIN_LIST_RUN:
            members.update(range(start, index))
        start = index
    return members


def _numbered_listing_lines(lines: list[str]) -> set[int]:
    """Lines inside a run of consecutive lines whose leading integers count up by one (1, 2, 3, ...): a code
    listing or a numbered table, not section structure. Dotted section numbers (1.1) never match."""
    numbers = [int(match.group(1)) if (match := _LEADING_INTEGER.match(line)) else None for line in lines]
    steps = [index > 0 and numbers[index] is not None and numbers[index - 1] is not None
             and numbers[index] == numbers[index - 1] + 1 for index in range(len(numbers))]
    members, start = set(), None
    for index in range(len(numbers) + 1):
        if index < len(numbers) and steps[index]:
            start = index - 1 if start is None else start
            continue
        if start is not None and index - start >= MIN_LIST_RUN:
            members.update(range(start, index))
        start = None
    return members


def detect_headings(documents) -> list[HeadingCandidate]:
    candidates, page_occurrences = [], {}
    document_base = 0
    for page_index, document in enumerate(documents):
        content, offset, lines = document.page_content or "", 0, []
        for raw_line in content.splitlines(keepends=True):
            raw_name = raw_line.strip()
            lines.append((raw_name, offset + max(raw_line.find(raw_name), 0)))
            offset += len(raw_line)
        names = [raw_name for raw_name, _start in lines]
        listing = _numbered_listing_lines(names)
        flags = [
            index not in listing and bool(normalize_heading(raw_name)) and (
                _looks_like_heading(raw_name) or _is_single_word_heading(
                    raw_name, names[index - 1] if index else "", names[index + 1] if index + 1 < len(names) else "")
            )
            for index, raw_name in enumerate(names)
        ]
        structures = [_structure(_display_heading(raw_name)) for raw_name in names]
        # Three or more heading-like lines of one kind in a row are a list or table column, not
        # sections; explicit Part/Chapter/Unit/Module/Section labels are kept.
        blocks = _consecutive_runs([structure[0] if flag else None for structure, flag in zip(structures, flags)])
        for index, ((raw_name, local_start), is_heading) in enumerate(zip(lines, flags)):
            name = _display_heading(raw_name)
            family, number_path, level = structures[index]
            if not is_heading or (index in blocks and family in ("dotted", "unnumbered")):
                continue
            normalized = normalize_heading(raw_name)
            candidate = HeadingCandidate(name, normalized, page_index, local_start, level, family, number_path, document_base + local_start)
            candidates.append(candidate)
            page_occurrences.setdefault(normalized, set()).add(page_index)
        document_base += len(content) + 1
    repeated_headers = {
        normalized for normalized, pages in page_occurrences.items()
        if len(pages) >= 2 and all(
            c.char_start <= 160 or c.char_start >= max(0, len(documents[c.page_index].page_content or "") - 160)
            for c in candidates if c.normalized == normalized
        )
    }
    seen, result = set(), []
    for candidate in candidates:
        key = (candidate.normalized, candidate.page_index, candidate.char_start)
        if candidate.normalized in repeated_headers or key in seen:
            continue
        seen.add(key)
        result.append(candidate)
    return result


def select_major_headings(headings: list[HeadingCandidate], document_length: int) -> tuple[list[HeadingCandidate], float]:
    structured = [heading for heading in headings if heading.family != "unnumbered"]
    unnumbered = len(structured) < len(headings)
    if structured:
        labeled = [heading for heading in structured if heading.family != "dotted"]
        if labeled:
            top_rank = min(_LABEL_RANK[heading.family] for heading in labeled)
            selected = [heading for heading in labeled if _LABEL_RANK[heading.family] == top_rank]
            coherent = len(selected) >= 2 and len({heading.family for heading in selected}) == 1
            confidence = 0.97 if coherent else 0.78
        else:
            minimum_depth = min(len(heading.number_path) for heading in structured)
            selected = [heading for heading in structured if len(heading.number_path) == minimum_depth]
            roots = [heading.number_path[0] for heading in selected if heading.number_path]
            coherent = len(selected) >= 2 and roots == sorted(roots) and len(roots) == len(set(roots))
            confidence = 0.96 if coherent else 0.76
        first_offset = min(heading.document_offset for heading in selected)
        covers = document_length - first_offset >= MIN_STRUCTURED_COVERAGE * document_length
        # Numbering is the major level only when it is coherent and spans the document. Otherwise (or
        # with no unnumbered headings to fall back to) it does not hide the unnumbered headings.
        if (coherent and covers) or not unnumbered:
            return selected, confidence
    if not headings:
        return [], 0.0
    ordered = sorted(headings, key=lambda item: item.document_offset)
    spans = [(ordered[i + 1].document_offset if i + 1 < len(ordered) else document_length) - h.document_offset for i, h in enumerate(ordered)]
    meaningful = [heading for heading, span in zip(ordered, spans) if span >= MIN_MEANINGFUL_SPAN]
    return (meaningful or ordered), (0.68 if meaningful else 0.52)
