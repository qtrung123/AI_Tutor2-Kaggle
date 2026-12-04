"""Running headers/footers removed from a document's page texts (generic, nothing document-specific)."""
import re
from collections import defaultdict

# A page-edge line counts as a running header/footer when it opens or closes at least this many pages.
MIN_REPEATED_PAGES = 3
MAX_PAGE_EDGE_LINE_WORDS = 12
MAX_EDGE_LINES = 4
# "3 Lecture 1: Basics", "12", "Page 4", "4 / 20", "4 of 20": lines whose number is a page number.
_PAGE_NUMBER = re.compile(r"^(?:(?:page|slide|trang)\s+)?(\d+)\b", re.IGNORECASE)
_TRAILING_PAGE_NUMBER = re.compile(r"\s(\d+)$")


def _edge_key(line: str) -> str:
    words = " ".join(re.sub(r"[^\w\s]", " ", line.casefold()).split())
    return re.sub(r"\d+", "#", words)


def _tracks_page_number(occurrences: list[tuple[int, str]]) -> bool:
    """Whether the line's number advances exactly with the page. "Step 1", "Step 2" on consecutive slides
    are headings, not page numbers: a trailing number counts only in a header that skips pages, as on the
    odd pages of a book ("CHAPTER TITLE 11", "CHAPTER TITLE 13")."""
    for pattern, trailing in ((_PAGE_NUMBER, False), (_TRAILING_PAGE_NUMBER, True)):
        matches = [(page, pattern.search(raw)) for page, raw in occurrences]
        if all(match for _page, match in matches) and len({int(match.group(1)) - page for page, match in matches}) == 1:
            pages = sorted(page for page, _match in matches)
            if not trailing or all(later - earlier > 1 for earlier, later in zip(pages, pages[1:])):
                return True
    return False


def _edge_lines_to_drop(page_lines: list[tuple[int, list[str]]], edges_open: set[tuple[int, int]],
                        min_pages: int, deeper: bool) -> dict[tuple[int, int], set]:
    """{(position, line index): page edges (0 = first line, -1 = last line) it was found on}"""
    found = defaultdict(list)   # key -> [(position in pages, line index, page, raw line)]
    sides = defaultdict(set)
    for position, (page, lines) in enumerate(page_lines):
        filled = [index for index, line in enumerate(lines) if line.strip()]
        for side in (0, -1):
            if not filled or (position, side) not in edges_open:
                continue
            index, raw = filled[side], lines[filled[side]].strip()
            if len(raw.split()) <= MAX_PAGE_EDGE_LINE_WORDS and _edge_key(raw):
                if not sides[position, index]:
                    found[_edge_key(raw)].append((position, index, page, raw))
                sides[position, index].add(side)
    drop = {}
    for lines in found.values():
        if len({position for position, *_rest in lines}) < min_pages:
            continue
        if _tracks_page_number([(page, raw) for _position, _index, page, raw in lines]):
            chosen = lines
        elif len({raw for *_rest, raw in lines}) == 1:
            # Deeper in a footer its first copy is usually still complete on an earlier page.
            positions, raw = {position for position, *_rest in lines}, lines[0][3]
            kept = deeper and any(raw == line.strip() for position, (_page, page_text) in enumerate(page_lines)
                                  if position not in positions for line in page_text)
            chosen = lines if kept else lines[1:]
        else:
            continue
        drop.update({(position, index): sides[position, index] for position, index, _page, _raw in chosen})
    return drop


def drop_repeated_page_edge_lines(pages: list[tuple[int, str]]) -> tuple[list[tuple[int, str]], int]:
    """Only lines at the top or bottom of pages are touched. A header that carries the page number goes
    everywhere; a line that is identical on every page (a footer, a repeated slide title) keeps its
    first copy, so no text is lost; anything else stays. A footer printed over several lines is peeled
    line by line, at most MAX_EDGE_LINES per edge. Returns (pages, number of removed lines)."""
    page_lines = [(page, text.splitlines()) for page, text in pages]
    edges_open = {(position, side) for position in range(len(pages)) for side in (0, -1)}
    removed = 0
    for depth in range(MAX_EDGE_LINES):
        # Below the first line, only text repeated across a third of the pages is a footer: code that
        # continues over a few slides also repeats its lines.
        min_pages = MIN_REPEATED_PAGES if depth == 0 else max(MIN_REPEATED_PAGES, len(pages) // 3)
        drop = _edge_lines_to_drop(page_lines, edges_open, min_pages, depth > 0)
        if not drop:
            break
        removed += len(drop)
        page_lines = [(page, [line for index, line in enumerate(lines) if (position, index) not in drop])
                      for position, (page, lines) in enumerate(page_lines)]
        # The next line counts as an edge only where a header/footer line was just removed.
        edges_open = {(position, side) for (position, _index), sides in drop.items() for side in sides}
    return ([(page, "\n".join(lines)) for page, lines in page_lines], removed) if removed else (pages, 0)
