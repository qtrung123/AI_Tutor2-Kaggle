"""Document text in, study notes out: the parts of the document-based Summary that need no LLM.

- document_pages: the PDF's own text per page, rebuilt from its indexed chunks in source order
  (chunk overlap removed). Topics and topic boundaries are never read.
- repair_broken_words: words split by the PDF extraction, joined only on evidence from the document.
- split_text: consecutive parts, cut at page/line boundaries, that join back to the exact text.
- parse_notes: the model's Markdown reply -> overview, sections, key takeaways.
- merge_sections: sections of all parts -> the stored `topic_summaries` shape the frontend renders.
"""
import math
import re
from collections import Counter

from config import CHUNK_OVERLAP

# pypdf keeps typographic ligatures ("eﬃcient"), which the model would copy into headings.
_LIGATURES = str.maketrans({"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl"})
_MIN_TEXT_OVERLAP = 10
_LATIN_WORD = re.compile(r"(?<!\w)[A-Za-z]+(?!\w)")
_CAPITAL_WORDS = frozenset("AND OR NOT XOR IF IS IN TO OF AS AT BY ON".split())
# A pair on one line; the second word is only looked at, so it can also start the next pair.
_WORD_PAIR = re.compile(r"(?<!\w)([A-Za-z]+) (?=([A-Za-z]+)(?!\w))")
_LINE_END_HYPHEN = re.compile(r"(?<![\w-])([A-Za-z]{2,})-\n([a-z]{2,})(?![\w-])([.,;:!?)\]’”\"]*) ?")

_HEADING = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$")
_BOLD_LINE = re.compile(r"^\s*\*\*([^*]+)\*\*\s*:?\s*$")
_BULLET = re.compile(r"^\s*(?:[-*+•–]|(\d{1,2}[.)]))\s+(.*\S)\s*$")
_TABLE_RULE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)*\|?\s*$")
_RULE = re.compile(r"^\s*(?:-{3,}|\*{3,}|_{3,})\s*$")
_OVERVIEW_HEADINGS = {"document overview", "overview"}
_TAKEAWAY_HEADINGS = {"key takeaways", "takeaways"}
# The layout example in the prompt; a small model sometimes copies it in front of the real heading.
_LAYOUT_EXAMPLE = re.compile(r"^heading of the (?:first|next) main section\s*[:\-–]?\s*", re.IGNORECASE)
_NUMBERING = re.compile(r"^\d{1,2}[.)]?\s+")
_CONTAINER_HEADINGS = {"main sections", "sections", "study notes", "notes", "main knowledge sections"}
_OUTLINE_NUMBER = re.compile(r"^\s*(?:\d{1,2}(?:\.\d{1,2})*[.)]|\d{1,2}(?:\.\d{1,2})+)\s+")
# "Virtual memory is ...": the subject of a defining first sentence (English, and Vietnamese "là").
_DEFINED_SUBJECT = re.compile(r"^(?:(?:the|an?)\s+)?((?:[\w/+#-]+\s+){0,5}?[\w/+#-]+)\s+(?:is|are|was|were|refers?\s+to|là)\s", re.IGNORECASE)
_FUNCTION_WORDS = frozenset("a an the of to in on at by for from with and or as its their this that is are là và của".split())
_NOT_A_SUBJECT = frozenset(
    "it they this that these those there we you he she one some many most all each every another other such no not "
    "what which who when where why how if because while section chapter text document part example đây đó nó".split())
_GENERIC_HEADING_WORDS = frozenset(
    "introduction overview summary conclusion background basic concept detail definition example step key point note "
    "main important idea general discussion setup mechanism outcome result purpose input output advantage disadvantage "
    "benefit feature characteristic explanation information more further additional continued part section".split())


def document_pages(chunks: list[dict]) -> list[tuple[int, str]]:
    """(page, text) in source order. Consecutive chunks repeat CHUNK_OVERLAP characters: the repeated
    text is cut using start_index, or by comparing the texts when a chunk carries no usable offset."""
    pages: dict[int, dict] = {}
    for chunk in chunks:
        content, metadata = str(chunk.get("content") or ""), chunk.get("metadata") or {}
        if not content.strip():
            continue
        start = metadata.get("start_index")
        start = int(start) if start is not None and int(start) >= 0 else None
        page = pages.setdefault(int(metadata.get("page", 0) or 0), {"text": "", "end": 0})
        text, end = page["text"], page["end"]
        if not text:
            page["text"] = content
        elif start is not None and end is not None and start >= end:
            page["text"] += ("\n" if start > end else "") + content
        else:
            repeated = None
            if start is not None and end is not None:
                # Trust the offsets only when the text really repeats (one page may hold two extractions).
                size = end - start
                if size >= len(content):
                    repeated = len(content) if content in text else None
                elif text.endswith(content[:size]):
                    repeated = size
            if repeated is None:
                repeated = next((size for size in range(min(CHUNK_OVERLAP, len(content), len(text)), _MIN_TEXT_OVERLAP - 1, -1)
                                 if text.endswith(content[:size])), 0)
            page["text"] += content[repeated:] if repeated else "\n" + content
        page["end"] = None if start is None or page["end"] is None else max(page["end"], start + len(content))
    return [(page, item["text"].translate(_LIGATURES)) for page, item in pages.items()]


def repair_broken_words(text: str) -> tuple[str, int]:
    """Join words the PDF extraction broke ("U NIX", "coun ter", "pro-" + line end + "gram"), only when the
    document itself proves it: the joined word also occurs intact, and the fragments occur nowhere else.
    "A LAN", "X AND Y", "data structure" and code identifiers therefore stay. Returns (text, repairs)."""
    repairs = 0

    def words_of(value: str) -> Counter:
        return Counter(_LATIN_WORD.findall(value))

    exact = words_of(text)
    intact = Counter()
    for word, count in exact.items():
        intact[word.casefold()] += count

    def join_line_end(match: re.Match) -> str:
        nonlocal repairs
        if not intact[(match.group(1) + match.group(2)).casefold()]:
            return match.group(0)
        repairs += 1
        return match.group(1) + match.group(2) + match.group(3) + "\n"

    text = _LINE_END_HYPHEN.sub(join_line_end, text)
    # Fragments left at a line-end hyphen ("ter-") say nothing about which words stand alone.
    plain = re.sub(r"[A-Za-z]+-\n[A-Za-z]+", " ", text)
    exact = words_of(plain)
    alone = Counter()
    for word, count in exact.items():
        alone[word.casefold()] += count
    pairs = Counter((left.casefold(), right.casefold()) for left, right in _WORD_PAIR.findall(plain))

    def broken(left: str, right: str) -> bool:
        together = pairs[left.casefold(), right.casefold()]
        if not together or any(len(part) > 1 and alone[part.casefold()] > together for part in (left, right)):
            return False
        if len(left) == 1:   # small capitals: "U NIX"; never the words "A"/"I" or an expression such as "B AND C"
            return left.isupper() and left not in "AI" and right.isupper() and len(right) > 1 \
                and right not in _CAPITAL_WORDS and alone[(left + right).casefold()] > 0
        return (left[1:] + right).islower() and right not in ("a", "i") and len(left + right) >= 5 \
            and exact[(left + right).lower()] > 0

    def join_pair(match: re.Match) -> str:
        nonlocal repairs
        if not broken(match.group(1), match.group(2)):
            return match.group(0)
        repairs += 1
        return match.group(1)

    return _WORD_PAIR.sub(join_pair, text), repairs


def _cut(text: str, target: int, lowest: int, highest: int) -> int:
    """The best boundary between lowest and highest: a page/paragraph break, a sentence or line end, a word."""
    for separator in ("\n\n", ".\n", "\n", " "):
        index = text.rfind(separator, lowest, highest)
        if index >= 0:
            return index + len(separator)
    return target


def split_text(text: str, max_chars: int, parts: int | None = None) -> list[str]:
    """Consecutive, similarly sized parts of at most max_chars; "".join(parts) == text. A nicer boundary
    never costs an extra part (an extra LLM call) while the remaining text still fits the planned ones."""
    remaining = parts or math.ceil(len(text) / max_chars)
    result = []
    while remaining > 1:
        target = min(math.ceil(len(text) / remaining), max_chars)
        cut = _cut(text, target, max(target * 3 // 4, len(text) - (remaining - 1) * max_chars),
                   min(max_chars, target + target // 8))
        result.append(text[:cut])
        text = text[cut:]
        remaining = max(remaining - 1, math.ceil(len(text) / max_chars))
    return [*result, text] if text else result


def _inline(text: str) -> str:
    """Markdown emphasis, code marks, escapes and LaTeX delimiters removed (the frontend renders plain
    text); `a**b` stays."""
    text = re.sub(r"<br\s*/?>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\\\((.+?)\\\)|\\\[(.+?)\\\]", lambda match: match.group(1) or match.group(2), text)
    text = re.sub(r"\\([*_#])", r"\1", text)
    text = re.sub(r"(?<!\w)\*\*(\S(?:.*?\S)?)\*\*(?!\w)", r"\1", text)
    return re.sub(r"\s+", " ", re.sub(r"`([^`]+)`", r"\1", text)).strip()


def _cells(line: str) -> list[str]:
    line = line.strip()
    line = line[1:] if line.startswith("|") else line
    line = line[:-1] if line.endswith("|") and not line.endswith("\\|") else line
    return [_inline(cell.replace("\\|", "|")) for cell in re.split(r"(?<!\\)\|", line)]


# A bar inside `code`, or a tight |V| between spaces or operators, belongs to the cell, not to the table.
_BAR_IN_CODE = re.compile(r"`[^`]*`")
_TIGHT_BARS = re.compile(r"(?<=[\s(+*/=,-])\|(\w{1,3})\|(?=[\s)+*/=,-])")
_HIDDEN_BAR = "\x00"


def _row_cells(line: str, width: int) -> list[str]:
    """The cells of a table row. Only a row with more cells than the table has columns is read again, with the
    bars of formulas kept in their cell: P(A|B), |V| + |E|, `a|b`."""
    cells = _cells(line)
    if len(cells) <= width:
        return cells
    line = _BAR_IN_CODE.sub(lambda match: match.group().replace("|", _HIDDEN_BAR), line)
    line = _TIGHT_BARS.sub(lambda match: f"{_HIDDEN_BAR}{match.group(1)}{_HIDDEN_BAR}", line)
    joined: list[str] = []
    for cell in _cells(line):
        if joined and sum(map(joined[-1].count, "([{")) > sum(map(joined[-1].count, ")]}")):
            joined[-1] = f"{joined[-1]}|{cell}"
        else:
            joined.append(cell)
    return [cell.replace(_HIDDEN_BAR, "|") for cell in joined] if len(joined) >= width else cells


def _blocks(lines: list[str]) -> list[dict]:
    """Paragraph, bullet and table blocks of a heading's body, in order."""
    blocks: list[dict] = []
    table_lines: list[str] = []
    rule_width = 0   # columns of the |---|---| line, when there is one
    open_block = False   # whether the next plain line continues the last block

    def close_table():
        nonlocal rule_width
        if len(table_lines) >= 2 and (rule_width or any(line.rstrip().endswith("|") for line in table_lines)):
            headers = _row_cells(table_lines[0], rule_width) if rule_width else _cells(table_lines[0])
            width = len(headers)
            rows = [_row_cells(line, width) for line in table_lines[1:]]
            rows = [(row + [""] * width)[:width - 1] + [" ".join(row[width - 1:]).strip()] for row in rows]
            blocks.append({"type": "table", "headers": headers, "rows": rows})
        else:
            # Lines that only start with a bar are prose ("|V| is the number of vertices"), not a table.
            blocks.extend({"type": "paragraph", "text": _inline(line)} for line in table_lines)
        rule_width = 0
        table_lines.clear()

    for line in lines:
        if line.lstrip().startswith("|"):
            if not _TABLE_RULE.match(line):
                table_lines.append(line)
            elif len(table_lines) == 1:
                rule_width = len(_cells(line))
            open_block = False
            continue
        close_table()
        if not line.strip() or _RULE.match(line):
            open_block = False
            continue
        bullet = _BULLET.match(line)
        if bullet:
            # A numbered step keeps its number: the list itself is rendered unnumbered.
            item = _inline(f"{bullet.group(1)} {bullet.group(2)}" if bullet.group(1) else bullet.group(2))
            if blocks and blocks[-1]["type"] == "bullets":
                blocks[-1]["items"].append(item)
            else:
                blocks.append({"type": "bullets", "items": [item]})
        elif open_block and blocks[-1]["type"] == "bullets":
            blocks[-1]["items"][-1] = _inline(f"{blocks[-1]['items'][-1]} {line}")
        elif open_block:
            blocks[-1]["text"] = _inline(f"{blocks[-1]['text']} {line}")
        else:
            blocks.append({"type": "paragraph", "text": _inline(line)})
        open_block = True
    close_table()
    return blocks


def block_text(block: dict) -> str:
    if block["type"] == "paragraph":
        return block["text"]
    if block["type"] == "bullets":
        return "\n".join(block["items"])
    return "\n".join(" | ".join(row) for row in [block["headers"], *block["rows"]])


def parse_notes(reply: str) -> dict:
    """{"overview", "sections": [{"heading", "groups": [(subheading, blocks)]}], "takeaways",
    "reached_takeaways"}. Tolerates an outer code fence, text before the first heading and shifted
    heading levels. A heading without content is dropped; nothing is invented for it."""
    lines = str(reply or "").strip().splitlines()
    if lines and re.match(r"^\s*```(?:markdown|md)?\s*$", lines[0]):
        lines = lines[1:-1] if lines[-1].strip() == "```" else lines[1:]
    nodes: list[tuple[int, str, list[str], bool]] = []   # (level, heading, body lines, written as a bold line)
    fenced = False
    for line in lines:
        if line.lstrip().startswith("```"):
            fenced = not fenced
            continue
        heading = None if fenced else _HEADING.match(line)
        bold = None if fenced or heading else _BOLD_LINE.match(line)
        if heading:
            nodes.append((len(heading.group(1)), _inline(heading.group(2)).strip("* ").rstrip(":"), [], False))
        elif bold and len(bold.group(1).split()) <= 12:
            nodes.append((3 if nodes else 2, _inline(bold.group(1)).rstrip(":"), [], True))
        elif nodes:
            nodes[-1][2].append(line)

    overview, takeaways, reached, sections, section_level = "", [], False, [], 2
    special, special_bold = "", False   # the overview/takeaways heading the current lines belong to
    for level, name, body, is_bold in nodes:
        name = _LAYOUT_EXAMPLE.sub("", name)
        key, blocks = _NUMBERING.sub("", name).casefold(), _blocks(body)
        # Titles inside the takeaways ("**Stability**" + a sentence) or a bold line in the overview belong there.
        if special == "takeaways" and (level >= 3 and not special_bold):
            text = " ".join(block_text(block).replace("\n", " ") for block in blocks)
            takeaways.append(f"{name}: {text}" if text else name)
            continue
        if special == "overview" and is_bold and not special_bold:
            overview = " ".join(filter(None, [overview, name, *(block_text(block).replace("\n", " ") for block in blocks)]))
            continue
        special = ""
        if key in _OVERVIEW_HEADINGS and not overview and not any(
                blocks for section in sections for _name, blocks in section["groups"]):
            special, special_bold = "overview", is_bold
            overview = " ".join(block_text(block).replace("\n", " ") for block in blocks).strip()
        elif key in _TAKEAWAY_HEADINGS:
            reached, special, special_bold = True, "takeaways", is_bold
            items = [item for block in blocks if block["type"] == "bullets" for item in block["items"]]
            items = items or [block["text"] for block in blocks if block["type"] == "paragraph"]
            takeaways = list(dict.fromkeys(re.sub(r"^\d{1,2}[.)]\s+", "", item) for item in items))
        elif key in _CONTAINER_HEADINGS and not blocks:
            section_level = level + 1
        elif level <= section_level or not sections:
            sections.append({"heading": name, "groups": [("", blocks)]})
        else:
            sections[-1]["groups"].append((name, blocks))
    for section in sections:
        section["groups"] = [(name, blocks) for name, blocks in section["groups"] if blocks]
    return {"overview": overview, "sections": [section for section in sections if section["groups"]],
            "takeaways": takeaways, "reached_takeaways": reached}


def section_text(section: dict) -> str:
    return "\n".join(line for name, blocks in section["groups"]
                     for line in ([name] if name else []) + [block_text(block) for block in blocks])


def heading_key(heading: str) -> str:
    """Comparison form of a heading: case, spacing and an outline number ("2.", "1.3") ignored."""
    return " ".join(_OUTLINE_NUMBER.sub("", heading).casefold().split()).rstrip(".:")


def _content_key(section: dict) -> str:
    return " ".join(section_text(section).casefold().split())


def _subject_words(text: str) -> set[str]:
    """Meaningful words, a plural "s" ignored."""
    return {word.rstrip("s") or word for word in re.findall(r"\w+", text.casefold()) if len(word) > 1 and word not in _FUNCTION_WORDS}


def _specific_heading(section: dict) -> str:
    """A heading taken from the section's own words, or "" when they do not clearly name one subject:
    its only subheading, or the subject its first sentence defines ("Virtual memory is ...") when the
    section keeps talking about it. Nothing is composed or guessed."""
    groups = section["groups"]
    names = list(dict.fromkeys(name for name, _blocks in groups if name))
    lead = " ".join(block_text(block) for name, blocks in groups if not name for block in blocks)
    candidates = []
    if len(names) == 1 and (not lead or _subject_words(names[0]) <= _subject_words(lead)):
        candidates.append(names[0])
    first = groups[0][1][0]
    match = _DEFINED_SUBJECT.match(first["text"]) if first["type"] == "paragraph" and not groups[0][0] else None
    if match:
        words = match.group(1).split()
        statements = [line.casefold() for _name, blocks in groups for block in blocks
                      for line in re.split(r"\n|(?<=[.!?])\s+", block_text(block)) if line.strip()]
        mentions = sum(match.group(1).casefold() in statement for statement in statements)
        if not {word.casefold() for word in words} & _NOT_A_SUBJECT and mentions >= 2 and mentions * 3 >= len(statements):
            candidates.append(match.group(1))
    for candidate in candidates:
        # It must say more than the repeated heading does, and more than "Example" or "Overview".
        if len(candidate) <= 70 and _subject_words(candidate) - _subject_words(section["heading"]) - _GENERIC_HEADING_WORDS:
            return candidate[0].upper() + candidate[1:]
    return ""


def rename_repeated_headings(sections: list[dict]) -> tuple[list[dict], list[tuple[str, str]]]:
    """Give a later section that repeats an earlier heading a heading from its own content. Sections,
    their order and their facts stay as they are; without a clear subject the heading is kept.
    Returns (sections, [(old heading, new heading)])."""
    taken = {heading_key(section["heading"]) for section in sections}
    first_content: dict[str, set[str]] = {}
    result, renamed = [], []
    for section in sections:
        key = heading_key(section["heading"])
        earlier = first_content.setdefault(key, set())
        content = _content_key(section)
        # An exact copy of an earlier section gets no second name: merge_sections removes it.
        heading = _specific_heading(section) if earlier and content not in earlier else ""
        earlier.add(content)
        if heading and heading_key(heading) not in taken:
            taken.add(heading_key(heading))
            renamed.append((section["heading"], heading))
            # The subheading that became the heading is not shown twice.
            section = {"heading": heading, "groups": [("" if heading_key(name) == heading_key(heading) else name, blocks)
                                                      for name, blocks in section["groups"]]}
        result.append(section)
    return result, renamed


def repeated_headings(sections: list[dict]) -> list[str]:
    """Headings (first spelling) that still name more than one section."""
    counts: dict[str, list[str]] = {}
    for section in sections:
        counts.setdefault(heading_key(section["heading"]), []).append(section["heading"])
    return [headings[0] for headings in counts.values() if len(headings) > 1]


def merge_sections(sections: list[dict], part_starts: frozenset[int] | set[int] = frozenset()) -> list[dict]:
    """Source-order sections of every part. Sections are never joined or dropped for their heading alone:
    only a section cut in two by a part boundary (`part_starts`: indexes of each later part's first
    section; same heading on both sides) is continued, statements repeated inside one section are kept
    once, and a section that is an exact copy of an earlier one is left out."""
    merged: list[dict] = []
    copies: set[tuple[str, str]] = set()
    seen: set[tuple[str, str]] = set()

    def fresh(name: str, text: str) -> bool:
        key = (name.casefold(), " ".join(text.casefold().split()))
        if key in seen:
            return False
        seen.add(key)
        return True

    for index, section in enumerate(sections):
        copy = (heading_key(section["heading"]), _content_key(section))
        if copy in copies:
            continue
        copies.add(copy)
        continued = index in part_starts and bool(merged) and merged[-1]["heading"].casefold() == section["heading"].casefold()
        if not continued:
            seen = set()   # the same sentence in another section is a fact about that section's subject
        groups = []
        for name, blocks in section["groups"]:
            kept = []
            for block in blocks:
                if block["type"] == "bullets":
                    items = [item for item in block["items"] if fresh(name, item)]
                    if items:
                        kept.append({"type": "bullets", "items": items})
                elif fresh(name, block_text(block)):
                    kept.append(block)
            if kept:
                groups.append((name, kept))
        if continued:
            merged[-1]["groups"].extend(groups)
        elif groups:
            merged.append({"heading": section["heading"], "groups": groups})
    return merged


def stored_sections(sections: list[dict]) -> list[dict]:
    """The `topic_summaries` shape saved and rendered so far: heading, lead paragraph, then blocks.
    A block without its own subheading has an empty subtopic_name (no extra heading is rendered)."""
    stored = []
    for number, section in enumerate(sections, start=1):
        section_id, overview, subsections = f"section_{number}", "", []
        for name, blocks in section["groups"]:
            for position, block in enumerate(blocks):
                if not name and not overview and not subsections and block["type"] == "paragraph":
                    overview = block["text"]
                    continue
                subsections.append({"subtopic_id": f"{section_id}_{len(subsections) + 1}",
                                    "subtopic_name": name if position == 0 else "", "content": block})
        stored.append({"topic_id": section_id, "topic_name": section["heading"], "overview": overview,
                       "subsections": subsections, "grounding_warnings": []})
    return stored
