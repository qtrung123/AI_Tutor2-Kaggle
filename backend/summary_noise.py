"""Running headers/footers removed from a document's page texts (generic, nothing document-specific)."""
import re
from collections import defaultdict

# A page-edge line counts as a running header/footer when it opens or closes at least this many pages.
MIN_REPEATED_PAGES = 3
MAX_PAGE_EDGE_LINE_WORDS = 12
# "3 Lecture 1: Basics", "12", "Page 4", "4 / 20", "4 of 20": lines whose number is a page number.
_PAGE_NUMBER = re.compile(r"^(?:(?:page|slide|trang)\s+)?(\d+)\b", re.IGNORECASE)


def _edge_key(line: str) -> str:
    words = " ".join(re.sub(r"[^\w\s]", " ", line.casefold()).split())
    return re.sub(r"\d+", "#", words)


def _tracks_page_number(occurrences: list[tuple[int, str]]) -> bool:
    """Whether the line's leading number advances exactly with the page. "Step 1", "Step 2" on
    consecutive slides do not match (the number is not leading), so real headings are never removed."""
    offsets = set()
    for page, raw in occurrences:
        match = _PAGE_NUMBER.match(raw)
        if not match:
            return False
        offsets.add(int(match.group(1)) - page)
    return len(offsets) == 1


def drop_repeated_page_edge_lines(pages: list[tuple[int, str]]) -> tuple[list[tuple[int, str]], int]:
    """Only first/last lines of pages are touched. A header that carries the page number goes
    everywhere; a line that is identical on every page (a footer, a repeated slide title) keeps its
    first copy, so no text is lost; anything else stays. Returns (pages, number of removed lines)."""
    page_lines = [(page, text.splitlines()) for page, text in pages]
    edges = defaultdict(list)   # key -> [(position in pages, line index, page, raw line)]
    for position, (page, lines) in enumerate(page_lines):
        filled = [index for index, line in enumerate(lines) if line.strip()]
        for index in dict.fromkeys([filled[0], filled[-1]] if filled else []):
            raw = lines[index].strip()
            if len(raw.split()) <= MAX_PAGE_EDGE_LINE_WORDS and _edge_key(raw):
                edges[_edge_key(raw)].append((position, index, page, raw))
    drop: set[tuple[int, int]] = set()
    for found in edges.values():
        if len({position for position, *_rest in found}) < MIN_REPEATED_PAGES:
            continue
        if _tracks_page_number([(page, raw) for _position, _index, page, raw in found]):
            drop.update((position, index) for position, index, _page, _raw in found)
        elif len({raw for *_rest, raw in found}) == 1:
            drop.update((position, index) for position, index, _page, _raw in found[1:])
    if not drop:
        return pages, 0
    return [(page, "\n".join(line for index, line in enumerate(lines) if (position, index) not in drop))
            for position, (page, lines) in enumerate(page_lines)], len(drop)
