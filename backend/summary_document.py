"""Document text in, study notes out: the parts of the document-based Summary that need no LLM.

- document_pages: the PDF's own text per page, rebuilt from its indexed chunks in source order
  (chunk overlap removed). Topics and topic boundaries are never read.
- split_text: consecutive parts, cut at page/line boundaries, that join back to the exact text.
- parse_notes: the model's Markdown reply -> overview, sections, key takeaways.
- merge_sections: sections of all parts -> the stored `topic_summaries` shape the frontend renders.
"""
import math
import re

from config import CHUNK_OVERLAP

# pypdf keeps typographic ligatures ("eﬃcient"), which the model would copy into headings.
_LIGATURES = str.maketrans({"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl"})
_MIN_TEXT_OVERLAP = 10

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


def _cut(text: str, target: int) -> int:
    """The best boundary in the last quarter before `target`: a page/paragraph break, a line, a word."""
    for separator in ("\n\n", "\n", " "):
        index = text.rfind(separator, target * 3 // 4, target)
        if index >= 0:
            return index + len(separator)
    return target


def split_text(text: str, max_chars: int, parts: int | None = None) -> list[str]:
    """Consecutive, similarly sized parts of at most max_chars; "".join(parts) == text."""
    remaining = parts or math.ceil(len(text) / max_chars)
    result = []
    while remaining > 1:
        cut = _cut(text, min(math.ceil(len(text) / remaining), max_chars))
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


def _blocks(lines: list[str]) -> list[dict]:
    """Paragraph, bullet and table blocks of a heading's body, in order."""
    blocks: list[dict] = []
    table: list[list[str]] = []
    table_lines: list[str] = []
    open_block = False   # whether the next plain line continues the last block

    def close_table():
        if len(table) >= 2:
            width = len(table[0])
            rows = [(row + [""] * width)[:width - 1] + [" ".join(row[width - 1:]).strip()] for row in table[1:]]
            blocks.append({"type": "table", "headers": list(table[0]), "rows": rows})
        elif table:
            # One line starting with a bar is prose ("|V| is the number of vertices"), not a table.
            blocks.append({"type": "paragraph", "text": _inline(table_lines[0])})
        table.clear()
        table_lines.clear()

    for line in lines:
        if line.lstrip().startswith("|"):
            if not _TABLE_RULE.match(line):
                table.append(_cells(line))
                table_lines.append(line)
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


def merge_sections(sections: list[dict]) -> list[dict]:
    """Source-order sections of every part, with a section cut in two by a part boundary (same heading
    on both sides) joined again and statements repeated under the same heading kept once."""
    merged: list[dict] = []
    seen: set[tuple[str, str, str]] = set()

    def fresh(heading: str, name: str, text: str) -> bool:
        # Per heading: "The worst case is O(n log n)." is a fact of Merge Sort and of Heap Sort.
        key = (heading.casefold(), name.casefold(), " ".join(text.casefold().split()))
        if key in seen:
            return False
        seen.add(key)
        return True

    for section in sections:
        groups = []
        for name, blocks in section["groups"]:
            kept = []
            for block in blocks:
                if block["type"] == "bullets":
                    items = [item for item in block["items"] if fresh(section["heading"], name, item)]
                    if items:
                        kept.append({"type": "bullets", "items": items})
                elif fresh(section["heading"], name, block_text(block)):
                    kept.append(block)
            if kept:
                groups.append((name, kept))
        if not groups:
            continue
        if merged and merged[-1]["heading"].casefold() == section["heading"].casefold():
            merged[-1]["groups"].extend(groups)
        else:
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
