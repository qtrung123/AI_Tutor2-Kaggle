"""Document-based Summary: the PDF's own text, in source order, to study notes in as few LLM calls as possible.

A document that fits one part is summarized by a single call (overview, sections, key takeaways). A longer
one is cut into consecutive parts, one call each, plus one short call that writes the overview and takeaways
from the finished notes. Extracted topics and their boundaries are not used.

The model replies in plain Markdown, not JSON (see backend/summary_document.py for parsing). A failed or
cut-off reply is retried for that piece of text only, then in two halves; nothing is saved unless every part
of the document has notes.
"""

import re
import time

from backend.llm_backend import ChatOllama

from backend.assessment_planner import _clip_to_boundary
from backend.document_retrieval import get_document_chunks, get_topic_chunks
from backend.indexed_document_store import get_indexed_document
from backend.model_registry import resolve_generation_model
from backend.prompt_loader import load_prompt, render_prompt
from backend.summary_document import (
    document_pages, heading_key, merge_sections, parse_notes, rename_repeated_headings, repair_broken_words,
    repeated_headings, section_text, split_text, stored_sections,
)
from backend.summary_noise import drop_repeated_page_edge_lines
from backend.summary_store import get_compatible_summary, save_summary
from config import DEFAULT_GENERATION_MODEL, GENERATION_KEEP_ALIVE

# v8: document-based Markdown notes. Topic-based v4-v7 summaries are not listed below, so a document's
# summary is regenerated once.
SUMMARY_VERSION = "document_summary_v8_source_order_markdown"
# Earlier format a structured document's saved summary is still served in (see accepted_summary_versions).
PREVIOUS_STRUCTURED_SUMMARY_VERSIONS = ("full_document_summary_v3_structured_study_notes_low_value_filter",)

# One call reads at most SUMMARY_PART_CHARS of text. Even at one token per character (far above English
# or Vietnamese text) the text, the instructions and the reserved reply fit the context window, so Ollama
# never silently drops the start of the prompt.
SUMMARY_NUM_CTX = 32768
SUMMARY_OUTPUT_TOKENS = 4096
SUMMARY_PART_CHARS = 24000
# Below this size a failing text is not cut in half: it is already a small request.
MIN_SPLIT_CHARS = 3000
MIN_TAKEAWAYS, MAX_TAKEAWAYS = 3, 7
# Earlier headings named in a later part's prompt: they must fit beside a full-size part (SUMMARY_PART_CHARS).
MAX_USED_HEADINGS_CHARS = 500
MAX_HEADING_LOG_CHARS = 80
# The retry changes the sampling: the same greedy decoding tends to fail the same way. Model, context
# window and output limit never change, so Ollama does not reload the model.
_ATTEMPT_OPTIONS = ({"temperature": 0}, {"temperature": 0.3, "repeat_penalty": 1.15})
_WORD_RE = re.compile(r"[^\W\d_]{4,}")
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
MIN_SECTION_WORD_SUPPORT = 0.3


def _subtopic_pieces(fragment: dict, subtopics: list[dict]) -> list[tuple[int, int, str]]:
    """Split one page-local fragment, in source order, at its subtopic boundaries: (start, end, subtopic_id),
    with "" for topic-level text between or around subtopics."""
    start = int(fragment["metadata"]["start_index"])
    end = start + len(fragment["content"])
    spans = []
    for subtopic in subtopics:
        clipped, _overlap = _clip_to_boundary(fragment, subtopic["boundary"])
        if clipped:
            spans.append((int(clipped["metadata"]["evidence_char_start"]), int(clipped["metadata"]["evidence_char_end"]),
                          str(subtopic.get("subtopic_id") or "")))
    pieces, cursor = [], start
    for span_start, span_end, subtopic_id in sorted(spans):
        if span_start > cursor:
            pieces.append((cursor, span_start, ""))
        span_start = max(span_start, cursor)
        if span_end > span_start:
            pieces.append((span_start, span_end, subtopic_id))
            cursor = span_end
    if cursor < end:
        pieces.append((cursor, end, ""))
    return pieces


def _summary_topic_evidence(document_id: str, topic: dict, owner_id: str) -> list[dict]:
    """Contiguous topic evidence, read by Flashcards (the Summary itself no longer uses topics): every
    character of the topic's boundary, once, in source order.

    Quiz/Flashcards' membership seeds (get_schema_topic_evidence) repeat the CHUNK_OVERLAP text of
    consecutive chunks, drop a chunk's topic-level text when the chunk also touches a subtopic, and label
    fragments with the chunk's primary subtopic. Notes need contiguous text instead, so each chunk is
    clipped to the topic boundary, the part an earlier chunk already covered is cut off, and the rest is
    split at subtopic boundaries and labeled with the subtopic it belongs to (TOPIC_LEVEL otherwise)."""
    if not isinstance(topic.get("boundary"), dict):
        return get_topic_chunks(document_id, str(topic["topic_id"]), owner_id)
    subtopics = [item for item in topic.get("subtopics") or [] if isinstance(item.get("boundary"), dict)]
    covered: dict[int, int] = {}   # page -> end offset already emitted (chunks arrive in source order)
    evidence = []
    for chunk in get_document_chunks(document_id, owner_id):
        clipped, _overlap = _clip_to_boundary(chunk, topic["boundary"])
        if not clipped:
            continue
        metadata = clipped["metadata"]
        page = int(metadata.get("page", 0) or 0)
        chunk_start = int((chunk.get("metadata") or {}).get("start_index", 0) or 0)
        start = max(int(metadata["evidence_char_start"]), covered.get(page, 0))
        end = int(metadata["evidence_char_end"])
        if end <= start:
            continue
        covered[page] = end
        content = str(chunk.get("content") or "")
        fragment = {"content": content[start - chunk_start:end - chunk_start], "metadata": {**metadata, "start_index": start}}
        for piece_start, piece_end, subtopic_id in _subtopic_pieces(fragment, subtopics):
            text = content[piece_start - chunk_start:piece_end - chunk_start]
            if text.strip():
                evidence.append({"content": text, "metadata": {
                    **metadata, "subtopic_id": subtopic_id, "evidence_subtopic_id": subtopic_id,
                    "evidence_char_start": piece_start, "evidence_char_end": piece_end,
                    "evidence_is_clipped": True,
                }})
    return evidence


def _usage(response) -> dict:
    usage = dict(getattr(response, "usage_metadata", {}) or {})
    metadata = dict(getattr(response, "response_metadata", {}) or {})
    for source, target in (("prompt_eval_count", "input_tokens"), ("eval_count", "output_tokens"),
                           ("total_duration", "total_duration_ns")):
        if source in metadata and target not in usage:
            usage[target] = metadata[source]
    return usage


def accepted_summary_versions(topics: list[dict]) -> tuple[str, ...]:
    """The summary formats that count as this document's current summary (newest format first). The v3
    format had no subsections for a document with one topic and no subtopics, so it does not count there."""
    if len(topics) == 1 and not topics[0].get("subtopics"):
        return (SUMMARY_VERSION,)
    return (SUMMARY_VERSION, *PREVIOUS_STRUCTURED_SUMMARY_VERSIONS)


def _used_headings_note(headings: list[str]) -> str:
    """Tells a later part which headings exist already. When they do not all fit, the first ones (where a
    document's title tends to appear) and then the latest ones are named."""
    unique = list({heading_key(heading): heading for heading in headings}.values())   # by first appearance
    chosen, size = [], 0
    for heading in [*unique[:3], *reversed(unique[3:])]:
        if size + len(heading) + 4 <= MAX_USED_HEADINGS_CHARS:
            chosen.append(heading)
            size += len(heading) + 4
    if not chosen:
        return ""
    names = "; ".join(f'"{heading}"' for heading in chosen)
    return (f" Headings already used for earlier parts: {names}. Do not use them again: name what this part adds. "
            "This concerns headings only; still cover all of this text.")


def _notes_prompt(document_id: str, text: str, part: int, parts: int, used_headings: list[str] | None = None) -> str:
    whole = parts == 1
    scope = ("It is the complete document." if whole else
             f"It is part {part} of {parts} of one document; the other parts are handled separately, so cover only this text."
             + _used_headings_note(used_headings or []))
    # A low minimum: long background passages must not force extra sections.
    min_sections, max_sections = min(3, max(1, len(text) // 7000)), min(10, len(text) // 1000 + 2)
    return render_prompt(
        "summary/document_notes.txt", scope=scope, document_id=document_id, text=text.strip(),
        min_sections=min_sections, max_sections=max_sections,
        layout=load_prompt(f"summary/document_notes_layout_{'full' if whole else 'part'}.txt"),
    )


def _overview_prompt(document_id: str, sections: list[dict]) -> str:
    """Every section is represented; only when all notes together exceed one part is each one shortened."""
    notes = [f"## {section['heading']}\n{section_text(section)}" for section in sections]
    if sum(map(len, notes)) > SUMMARY_PART_CHARS:
        notes = [text[:SUMMARY_PART_CHARS // len(notes)] for text in notes]
    return render_prompt("summary/document_overview.txt", document_id=document_id, notes="\n\n".join(notes))


class _Generation:
    """The LLM calls of one summary: one client per sampling option set, usage and retry counts."""

    def __init__(self, runtime_model: str, document_id: str):
        self.runtime_model, self.document_id = runtime_model, document_id
        self.clients: dict[int, ChatOllama] = {}
        self.usage: dict = {}
        self.calls = self.retries = self.splits = 0
        self.last_error = ""
        self.headings: list[str] = []   # of the accepted replies so far, in source order

    def _client(self, attempt: int):
        if attempt not in self.clients:
            self.clients[attempt] = ChatOllama(
                model=self.runtime_model, num_ctx=SUMMARY_NUM_CTX, num_predict=SUMMARY_OUTPUT_TOKENS,
                keep_alive=GENERATION_KEEP_ALIVE, **_ATTEMPT_OPTIONS[attempt])
        return self.clients[attempt]

    def ask(self, label: str, prompt: str, problem) -> dict | None:
        """Parsed notes of the first acceptable reply, or None. `problem(notes, truncated)` names what
        makes a reply unusable ("" = usable)."""
        for attempt in range(len(_ATTEMPT_OPTIONS)):
            self.calls += 1
            self.retries += attempt > 0
            started, notes, truncated, metadata = time.perf_counter(), None, False, {}
            try:
                response = self._client(attempt).invoke(prompt)
                metadata = dict(getattr(response, "response_metadata", {}) or {})
                for key, value in _usage(response).items():
                    if isinstance(value, (int, float)):
                        self.usage[key] = self.usage.get(key, 0) + value
                truncated = metadata.get("done_reason") == "length"
                notes = parse_notes(response.content)
                if truncated and notes["takeaways"]:
                    notes["takeaways"].pop()   # its sentence was cut off
                error = problem(notes, truncated)
            except Exception as exception:   # a raised model/runtime failure, e.g. "token repeat limit reached"
                error = str(exception) or type(exception).__name__
            print(f"[summary] call={self.calls} {label} attempt={attempt + 1} prompt_chars={len(prompt)} "
                  f"sections={len(notes['sections']) if notes else 0} done_reason={metadata.get('done_reason')} "
                  f"prompt_tokens={metadata.get('prompt_eval_count')} output_tokens={metadata.get('eval_count')} "
                  f"seconds={time.perf_counter() - started:.1f}" + (f" error={error[:200]}" if error else ""))
            if not error:
                return notes
            self.last_error = error
            if truncated:
                break   # the same text would fill the output limit again: only a shorter text helps
        return None

    def part_notes(self, text: str, part: int, parts: int, label: str, may_split: bool = True) -> list[dict]:
        """Notes for one piece of text: a list of parsed replies in source order (two when it was halved)."""
        def problem(notes, truncated):
            if not notes["sections"]:
                return "the reply contains no sections"
            if any(not section["heading"] for section in notes["sections"]):
                return "a section heading is missing"
            # A cut-off reply is complete only when the sections were already finished.
            return "the reply was cut off at the output limit" if truncated and not notes["reached_takeaways"] else ""

        notes = self.ask(label, _notes_prompt(self.document_id, text, part, parts, self.headings), problem)
        if notes:
            headings = [section["heading"] for section in notes["sections"]]
            self.headings.extend(headings)
            print(f"[summary] {label} headings={_loggable(headings)}")
            return [notes]
        if may_split and len(text) >= MIN_SPLIT_CHARS:
            self.splits += 1
            halves = split_text(text, SUMMARY_PART_CHARS, parts=2)
            return [notes for number, half in enumerate(halves, start=1) for notes in self.part_notes(
                half, number, len(halves), f"{label} half={number}/{len(halves)}", may_split=False)]
        raise ValueError(f"Summary model did not return usable notes for {label}. Last error: {self.last_error}")

    def overview(self, sections: list[dict]) -> dict:
        notes = self.ask("overview", _overview_prompt(self.document_id, sections),
                         lambda notes, _truncated: "" if _has_overview(notes) else "the overview or the key takeaways are missing")
        if not notes:
            raise ValueError(f"Summary model did not return a document overview with key takeaways. Last error: {self.last_error}")
        return notes


def _loggable(headings: list[str]) -> list[str]:
    """Generated headings only, shortened: never section content or document text."""
    return [heading[:MAX_HEADING_LOG_CHARS] for heading in headings]


def _assembled_sections(replies: list[dict]) -> tuple[list[dict], dict]:
    """All replies' sections in source order, with repeated headings made specific where their content allows."""
    sections, part_starts = [], set()
    for notes in replies:
        if sections:
            part_starts.add(len(sections))
        sections.extend(notes["sections"])
    sections, renamed = rename_repeated_headings(sections)
    sections = merge_sections(sections, part_starts)
    kept = repeated_headings(sections)
    print(f"[summary] merged headings={_loggable([section['heading'] for section in sections])}"
          + (f" renamed={[tuple(_loggable(list(pair))) for pair in renamed]}" if renamed else "")
          + (f" repeated_headings_kept={_loggable(kept)} (no clear subject in their content)" if kept else ""))
    return sections, {"headings_renamed": len(renamed), "repeated_headings_kept": len(kept)}


def _has_overview(notes: dict) -> bool:
    return bool(notes["overview"]) and len(notes["takeaways"]) >= MIN_TAKEAWAYS


def _add_grounding_warnings(stored: list[dict], sections: list[dict], text: str) -> int:
    """Flag (never rewrite or drop) sections whose words or numbers are mostly absent from the document."""
    words = {word.casefold() for word in _WORD_RE.findall(text)}
    numbers = set(_NUMBER_RE.findall(text))
    flagged = 0
    for item, section in zip(stored, sections):
        content = section_text(section)
        used = {word.casefold() for word in _WORD_RE.findall(content)}
        if used and len(used & words) < MIN_SECTION_WORD_SUPPORT * len(used):
            item["grounding_warnings"].append("low_lexical_support_from_document")
        # Single digits are skipped: they are mostly step numbers and counts.
        unknown = sorted(number for number in set(_NUMBER_RE.findall(content)) - numbers if len(number) > 1)
        if unknown:
            item["grounding_warnings"].append(f"numbers_not_in_document: {', '.join(unknown[:5])}")
        flagged += bool(item["grounding_warnings"])
    return flagged


def generate_document_summary(owner_id: str, document_id: str, model_id: str | None = None, regenerate: bool = False,
                              cache_only: bool = False) -> dict:
    total_started = time.perf_counter()
    document = get_indexed_document(owner_id, document_id)
    if not document:
        raise ValueError("Document not found.")
    selected_model = model_id or DEFAULT_GENERATION_MODEL
    runtime_model = resolve_generation_model(selected_model)
    identity = {
        "owner_id": owner_id, "document_id": document_id,
        "document_hash": str(document.get("hash") or ""),
        "topic_schema_version": int(document.get("topic_schema_version", 0)),
        "summary_version": SUMMARY_VERSION, "model_id": selected_model, "runtime_model": runtime_model,
    }
    if not regenerate:
        cached = get_compatible_summary(identity, accepted_summary_versions(list(document.get("topics") or [])))
        if cached:
            cached["cache_hit"] = True
            return cached
        if cache_only:
            # The screen only asks "does this summary exist?": answer without generating anything.
            return {"status": "not_generated", "document_id": document_id, "model_id": selected_model, "cache_hit": False}

    retrieval_started = time.perf_counter()
    pages, removed_lines = drop_repeated_page_edge_lines(document_pages(get_document_chunks(document_id, owner_id)))
    text, repaired_words = repair_broken_words("\n\n".join(page_text.strip() for _page, page_text in pages if page_text.strip()))
    if not text:
        raise ValueError("Document has no indexed text to summarize.")
    parts = split_text(text, SUMMARY_PART_CHARS)
    retrieval_ms = round((time.perf_counter() - retrieval_started) * 1000)

    generation = _Generation(runtime_model, document_id)
    notes_started = time.perf_counter()
    replies = [notes for number, part in enumerate(parts, start=1)
               for notes in generation.part_notes(part, number, len(parts), f"part={number}/{len(parts)}")]
    sections, heading_metrics = _assembled_sections(replies)
    notes_ms = round((time.perf_counter() - notes_started) * 1000)
    overview_started = time.perf_counter()
    # The single call already wrote the overview and takeaways; otherwise one short call adds them.
    final = replies[0] if len(replies) == 1 and _has_overview(replies[0]) else generation.overview(sections)
    final_summary = {"overview": final["overview"], "key_takeaways": final["takeaways"][:MAX_TAKEAWAYS]}
    overview_ms = round((time.perf_counter() - overview_started) * 1000)

    stored_notes = stored_sections(sections)
    flagged = _add_grounding_warnings(stored_notes, sections, text)
    metrics = {"chunk_retrieval_ms": retrieval_ms, "notes_ms": notes_ms, "overview_ms": overview_ms,
               "llm_calls": generation.calls, "llm_retries": generation.retries, "split_parts": generation.splits,
               "document_chars": len(text), "document_parts": len(parts), "page_noise_lines_removed": removed_lines,
               "broken_words_repaired": repaired_words,
               "flagged_sections": flagged, **heading_metrics, "usage": generation.usage}
    persistence_started = time.perf_counter()
    stored = save_summary(identity, stored_notes, final_summary, metrics)
    metrics["persistence_ms"] = round((time.perf_counter() - persistence_started) * 1000)
    metrics["total_ms"] = round((time.perf_counter() - total_started) * 1000)
    stored["metrics"] = metrics
    stored["cache_hit"] = False
    print(f"[summary] owner={owner_id} document={document_id} model={selected_model} sections={len(stored_notes)} "
          + " ".join(f"{key}={value}" for key, value in metrics.items()))
    return stored
