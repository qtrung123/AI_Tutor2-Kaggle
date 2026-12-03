"""Grounded full-document summarization over existing indexed chunks: topic notes in a few bounded
calls (missing topics retried in smaller requests, see _TOPIC_ATTEMPTS), then one synthesis call."""

import json
import re
import time

from backend.llm_backend import ChatOllama

from backend.indexed_document_store import get_indexed_document
from backend.llm_json import parse_json_object
from backend.model_registry import resolve_generation_model
from backend.prompt_loader import load_prompt, render_prompt
from backend.assessment_planner import _clip_to_boundary
from backend.document_retrieval import get_document_chunks, get_topic_chunks
from backend.summary_noise import drop_repeated_page_edge_lines, is_administrative_only
from backend.summary_store import get_compatible_summary, save_summary
from config import DEFAULT_GENERATION_MODEL, GENERATION_KEEP_ALIVE

# v5: contiguous, de-duplicated topic evidence; topics without subsections get a complete overview note;
# grounding rules for tables, code and formulas; a synthesis that links topics sharing an example. v4
# summaries are deliberately not listed below, so every document's summary is regenerated once.
# v6: a topic without extracted subtopics but with enough evidence gets evidence-derived subsections,
# also in multi-topic documents; v5 summaries are not listed below, so they are regenerated once.
# v7: running headers/footers removed from the evidence, administrative-only topics and subtopics
# (title/licence pages, footers) no longer get notes, a topic with subtopics keeps its substantial
# topic-level evidence in a complete overview, at most SUMMARY_DERIVED_TOPICS_PER_CALL derived topics
# per call, stricter derived-heading grounding; v6 summaries are regenerated once.
SUMMARY_VERSION = "full_document_summary_v7_clean_evidence_complete_overviews"
# Earlier formats a saved summary is still served in. v4 changed the notes only for documents with no
# detected structure (one topic without subtopics); topic batching changed how notes are requested,
# not their shape. So a structured document's v3 summary stays valid instead of forcing every user to
# regenerate (new LLM calls); an unstructured document's v3 summary (no subsections) does not.
PREVIOUS_STRUCTURED_SUMMARY_VERSIONS = ("full_document_summary_v3_structured_study_notes_low_value_filter",)
MAX_CHARS_PER_CHUNK = 1200
MAX_DERIVED_SECTIONS = 6
# A topic without extracted subtopics gets evidence-derived subsections only from this much evidence on;
# shorter topics (a title block, a closing licence page, a short definition) keep one overview note.
MIN_DERIVED_SECTION_EVIDENCE_CHARS = 600
# A derived subsection whose meaningful words are at least this share of the overview's or an earlier
# subsection's words repeats it and is dropped.
DERIVED_SECTION_REDUNDANCY_RATIO = 0.8
DERIVE_SECTIONS_MARKER = "DERIVE_FROM_EVIDENCE"
# A topic with subtopics whose own TOPIC_LEVEL evidence (outside every subtopic, heading excluded) is at
# least this long gets a complete overview note for it; subsections only cover their own subtopic text.
MIN_TOPIC_LEVEL_NOTE_CHARS = 200
COMPLETE_OVERVIEW_MARKER = "COMPLETE_TOPIC_LEVEL_NOTE"
# Derived-section topics write the longest replies; a call carries at most this many of them.
SUMMARY_DERIVED_TOPICS_PER_CALL = 2
# Topic notes are generated a few topics per call: asked for ten topics in one JSON reply, Qwen 2.5 7B
# may close the list after the first object ("returned 1 topic summaries for 10 requested"). Each
# call's prompt plus its reserved output must fit SUMMARY_NUM_CTX, so Ollama never silently drops the
# start of the prompt (the instructions) and a runaway reply stops at num_predict.
SUMMARY_NUM_CTX = 32768
SUMMARY_TOPICS_PER_CALL = 4
SUMMARY_OUTPUT_TOKENS_PER_TOPIC = 1500
# Topic-note attempts, in order: (scope, sampling options). A batch call that raises (e.g. Ollama's
# "token repeat limit reached") or returns broken JSON loses every topic in it, and retrying the same
# prompt with the same greedy decoding tends to fail the same way. So each retry changes the sampling
# (higher temperature/repeat_penalty, the model itself never changes) and shrinks the request: the
# batch's missing topics once more together, then each still-missing topic alone, and finally alone
# without derived subsections (overview note + required subtopics only: the same evidence, a shorter
# reply). The first attempt keeps the v6 options unchanged.
_TOPIC_ATTEMPTS = (
    ("batch", {}),
    ("batch", {"temperature": 0.2, "repeat_penalty": 1.15}),
    ("single", {"temperature": 0.3, "repeat_penalty": 1.2}),
    ("single_plain", {"temperature": 0.3, "repeat_penalty": 1.25}),
)
SUMMARY_TOPIC_ATTEMPTS = len(_TOPIC_ATTEMPTS)
_CHARS_PER_TOKEN_ESTIMATE = 2   # conservative for mixed English/Vietnamese text (see flashcard_service)
_WORD_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9_-]{2,}")
_STOP_WORDS = {
    "about", "after", "also", "and", "are", "because", "been", "being", "between", "both",
    "can", "does", "each", "for", "from", "has", "have", "into", "its", "more", "only",
    "other", "over", "such", "summary", "than", "that", "the", "their", "these", "they",
    "this", "those", "through", "topic", "using", "was", "were", "which", "with", "within",
}
_OBVIOUSLY_UNRELATED_PATTERNS = (
    "unrelated to the supplied", "unrelated to the provided", "cannot summarize the provided",
    "cannot summarize the supplied", "no information was provided", "no evidence was provided",
)
_UNSUPPORTED_SUBTOPIC_PATTERNS = (
    "not detailed in the provided evidence", "not detailed in the supplied evidence",
    "not provided in the evidence", "not supported by the evidence", "insufficient evidence",
    "no information is provided", "no details are provided", "not discussed in the evidence",
    "not mentioned in the evidence", "the evidence does not describe", "the evidence does not explain",
)
_TRIVIAL_SUBTOPIC_WORDS = {
    "concept", "concepts", "covered", "covers", "described", "describes", "details", "discussed",
    "discusses", "explained", "explains", "important", "information", "overview", "section",
}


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
    """Summary's evidence: every character of the topic's boundary, once, in source order.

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


def _derives_sections(topics: list[dict]) -> bool:
    """One topic with no extracted subtopics (e.g. the topic_document_overview fallback) means the
    document has no usable structure, so its subsections are derived from the evidence instead."""
    return len(topics) == 1 and not topics[0].get("subtopics")


def _derive_flags(topic_evidence: list[tuple[dict, list[dict]]]) -> list[bool]:
    """Per topic, whether its subsections are derived from its evidence: a topic without extracted
    subtopics whose evidence is long enough to hold several ideas (or the only topic of an unstructured
    document). Short topics and topics with subtopics keep the required-subtopic contract."""
    unstructured = _derives_sections([topic for topic, _chunks in topic_evidence])
    return [not topic.get("subtopics") and (
        unstructured or len(_evidence_text(chunks).strip()) >= MIN_DERIVED_SECTION_EVIDENCE_CHARS
    ) for topic, chunks in topic_evidence]


def _topic_level_chars(topic: dict, chunks: list[dict]) -> int:
    """Length of the evidence outside every subtopic (TOPIC_LEVEL), without the topic's heading line."""
    heading = str(topic.get("name") or "").strip().casefold()
    text = "\n".join(str(chunk.get("content") or "") for chunk in chunks
                     if not (chunk.get("metadata") or {}).get("subtopic_id"))
    return len("".join(line.strip() for line in text.splitlines() if line.strip().casefold() != heading))


def _prepared_evidence(evidence: list[tuple[dict, list[dict]]]) -> tuple[list[tuple[dict, list[dict]]], dict]:
    """Summary-only cleanup of the topic evidence (source order kept, nothing paraphrased):
    running headers/footers are removed; administrative-only subtopics (a footer or URL detected as a
    heading) stop being required subsections and their text becomes topic-level text; administrative-
    only topics (a title or licence page) are left out while the document has other topics."""
    evidence, removed_lines = drop_repeated_page_edge_lines(evidence)
    prepared, skipped_topics, demoted_subtopics = [], [], []
    for topic, chunks in evidence:
        if not chunks:
            continue
        administrative = {
            str(item["subtopic_id"]) for item in topic.get("subtopics") or []
            if is_administrative_only([item.get("name")], [
                chunk for chunk in chunks if (chunk.get("metadata") or {}).get("subtopic_id") == item["subtopic_id"]])
        }
        if administrative:
            demoted_subtopics.extend(sorted(administrative))
            topic = {**topic, "subtopics": [item for item in topic.get("subtopics") or []
                                            if str(item["subtopic_id"]) not in administrative]}
            chunks = [{**chunk, "metadata": {**(chunk.get("metadata") or {}), "subtopic_id": "", "evidence_subtopic_id": ""}}
                      if (chunk.get("metadata") or {}).get("subtopic_id") in administrative else chunk
                      for chunk in chunks]
        prepared.append((topic, chunks))
    names = lambda topic: [topic.get("name"), *(item.get("name") for item in topic.get("subtopics") or [])]  # noqa: E731
    administrative_topics = {index for index, (topic, chunks) in enumerate(prepared) if is_administrative_only(names(topic), chunks)}
    if len(administrative_topics) < len(prepared):   # never leave a document without notes
        skipped_topics = [str(prepared[index][0]["topic_id"]) for index in sorted(administrative_topics)]
        prepared = [item for index, item in enumerate(prepared) if index not in administrative_topics]
    return prepared, {"page_noise_lines_removed": removed_lines, "administrative_topics_skipped": skipped_topics,
                      "administrative_subtopics_demoted": demoted_subtopics}


def accepted_summary_versions(topics: list[dict]) -> tuple[str, ...]:
    """The summary formats that count as this document's current summary (newest format first)."""
    return (SUMMARY_VERSION,) if _derives_sections(topics) else (SUMMARY_VERSION, *PREVIOUS_STRUCTURED_SUMMARY_VERSIONS)


def _topic_prompt(document_id: str, topic_evidence: list[tuple[dict, list[dict]]],
                  derive: bool | list[bool] | None = None) -> str:
    # `derive` is per topic (see _derive_flags); one bool applies to every block. A one-topic batch of a
    # structured document is decided by that topic's own evidence, not by the batch size.
    flags = (_derive_flags(topic_evidence) if derive is None
             else [derive] * len(topic_evidence) if isinstance(derive, bool) else list(derive))
    sections = []
    for (topic, chunks), derive in zip(topic_evidence, flags):
        evidence = []
        for chunk in chunks:
            metadata = chunk.get("metadata") or {}
            content = str(chunk.get("content") or "").strip()[:MAX_CHARS_PER_CHUNK]
            evidence.append(
                f"[chunk_id={metadata.get('chunk_id') or metadata.get('chunk')} "
                f"page={metadata.get('page', 'unknown')} "
                f"subtopic_id={metadata.get('subtopic_id') or 'TOPIC_LEVEL'}]\n{content}"
            )
        joined_evidence = "\n\n".join(evidence)
        subtopics = [
            {"subtopic_id": str(item["subtopic_id"]), "subtopic_name": str(item.get("name") or item["subtopic_id"])}
            for item in topic.get("subtopics") or []
        ]
        subtopic_line = (
            f"SUBSECTIONS: {DERIVE_SECTIONS_MARKER}" if derive
            else f"REQUIRED_SUBTOPICS_IN_ORDER: {json.dumps(subtopics, ensure_ascii=False)}"
        )
        if not derive and subtopics and _topic_level_chars(topic, chunks) >= MIN_TOPIC_LEVEL_NOTE_CHARS:
            subtopic_line += f"\nOVERVIEW: {COMPLETE_OVERVIEW_MARKER}"
        sections.append(
            f"TOPIC_ID: {topic['topic_id']}\n"
            f"TOPIC_NAME: {topic.get('name') or topic['topic_id']}\n"
            f"{subtopic_line}\n"
            f"EVIDENCE:\n{joined_evidence}\n"
            "END_TOPIC"
        )
    joined_sections = "\n\n".join(sections)
    derive_instructions = "\n" + render_prompt(
        "summary/derive_sections_instructions.txt", marker=DERIVE_SECTIONS_MARKER, max_sections=MAX_DERIVED_SECTIONS,
    ) + "\n" if any(flags) else ""
    identity = "derived" if all(flags) else "required" if not any(flags) else "mixed"
    subsection_identity = load_prompt(f"summary/subsection_identity_{identity}.txt")
    return render_prompt(
        "summary/topic_notes.txt",
        derive_instructions=derive_instructions,
        subsection_identity=subsection_identity,
        complete_overview_marker=COMPLETE_OVERVIEW_MARKER,
        document_id=document_id,
        topic_blocks=joined_sections,
    )


def _tokens(text: str) -> set[str]:
    return {token.lower() for token in _WORD_RE.findall(str(text)) if token.lower() not in _STOP_WORDS}


def _evidence_text(chunks: list[dict]) -> str:
    return "\n".join(str(chunk.get("content") or "") for chunk in chunks)


def _bind_ordered_responses(raw_items, requested_ids: list[str], id_field: str, label: str) -> tuple[list[dict], bool]:
    """Bind a complete model list to backend-owned identities and order."""
    if not isinstance(raw_items, list) or len(raw_items) != len(requested_ids):
        raise ValueError(
            f"Summary model returned {len(raw_items) if isinstance(raw_items, list) else 0} "
            f"{label} for {len(requested_ids)} requested {label}."
        )
    if any(not isinstance(item, dict) for item in raw_items):
        raise ValueError(f"Summary model returned an incomplete or ambiguous {label} response.")
    returned_ids = [str(item.get(id_field) or "") for item in raw_items]
    if len(set(returned_ids)) != len(returned_ids):
        raise ValueError(f"Summary model returned duplicate {label} IDs.")
    unknown = sorted(set(returned_ids) - set(requested_ids))
    if unknown:
        raise ValueError(f"Summary model returned unknown {label} IDs: {', '.join(unknown)}.")
    missing = sorted(set(requested_ids) - set(returned_ids))
    if missing:
        raise ValueError(f"Summary model omitted required {label} IDs: {', '.join(missing)}.")
    by_id = dict(zip(returned_ids, raw_items))
    return [by_id[item_id] for item_id in requested_ids], False


def _bind_topic_responses(raw_topics, topics: list[dict]) -> tuple[list[dict], bool]:
    """Bind a structurally complete response to backend-owned topic identities and order."""
    requested_ids = [str(topic["topic_id"]) for topic in topics]
    bound, rebound = _bind_ordered_responses(raw_topics, requested_ids, "topic_id", "topic summaries")
    if any(not str(item.get("overview") or "").strip() for item in bound):
        raise ValueError("Summary model returned an incomplete or ambiguous topic summary response.")
    return bound, rebound


def _normalized_subsection_content(item: dict) -> dict | None:
    content_type = str(item.get("content_type") or "").strip().lower()
    if content_type == "paragraph":
        text = str(item.get("paragraph") or "").strip()
        if not text:
            return None
        return {"type": "paragraph", "text": text}
    if content_type == "bullets":
        bullets = [str(value).strip() for value in item.get("bullets") or [] if str(value).strip()]
        if not bullets:
            return None
        return {"type": "bullets", "items": bullets}
    if content_type == "table":
        table = item.get("table") or {}
        headers = [str(value).strip() for value in table.get("headers") or [] if str(value).strip()]
        rows = [[str(value).strip() for value in row] for row in table.get("rows") or [] if isinstance(row, list)]
        if not headers and not rows:
            return None
        if not headers or not rows or any(len(row) != len(headers) for row in rows):
            raise ValueError("Structured summary table must have headers and equally sized rows.")
        return {"type": "table", "headers": headers, "rows": rows}
    raise ValueError("Structured summary subsection has an unsupported content_type.")


def _bind_optional_subtopics(raw_items, expected_subtopics: list[dict]) -> tuple[list[tuple[dict, dict]], bool]:
    """Bind an optional model subset to existing subtopics without inventing or merging identities."""
    if not isinstance(raw_items, list):
        raw_items = []
    expected_ids = [str(item["subtopic_id"]) for item in expected_subtopics]
    by_id = {}
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        subtopic_id = str(item.get("subtopic_id") or "")
        if subtopic_id in expected_ids and subtopic_id not in by_id:
            by_id[subtopic_id] = item
    bound = [(subtopic, by_id[subtopic_id]) for subtopic, subtopic_id in zip(expected_subtopics, expected_ids) if subtopic_id in by_id]
    return bound, len(bound) != len(raw_items)


def _bind_derived_sections(raw_items, evidence_text: str) -> list[tuple[dict, dict]]:
    """Accept model-derived headings for a topic without extracted subtopics only when they are grounded and distinct."""
    evidence_lower = evidence_text.lower()
    bound, seen = [], set()
    for item in raw_items if isinstance(raw_items, list) else []:
        if not isinstance(item, dict):
            continue
        heading = re.sub(r"\s+", " ", str(item.get("heading") or "")).strip()
        heading_tokens = _tokens(heading) - _TRIVIAL_SUBTOPIC_WORDS
        # Substring match also grounds headings in PDFs extracted without spaces between words. At least
        # half of the heading's meaningful words must come from the evidence, not just one shared word.
        grounded = sum(token in evidence_lower for token in heading_tokens)
        if not heading_tokens or heading.casefold() in seen or grounded * 2 < len(heading_tokens):
            continue
        seen.add(heading.casefold())
        bound.append(({"name": heading}, item))
        if len(bound) == MAX_DERIVED_SECTIONS:
            break
    return bound


def _content_text(content: dict) -> str:
    if content["type"] == "paragraph":
        return content["text"]
    if content["type"] == "bullets":
        return " ".join(content["items"])
    return " ".join([*content["headers"], *(cell for row in content["rows"] for cell in row)])


def _subsection_statements(content: dict) -> list[str]:
    if content["type"] == "paragraph":
        return [content["text"]]
    if content["type"] == "bullets":
        return list(content["items"])
    return [" ".join([*content["headers"], *row]) for row in content["rows"]]


def _is_low_value_subsection(subtopic: dict, content: dict | None) -> bool:
    if not content:
        return True
    heading_tokens = _tokens(str(subtopic.get("name") or subtopic.get("subtopic_id") or ""))
    for statement in _subsection_statements(content):
        normalized = statement.strip().lower()
        if not normalized or any(pattern in normalized for pattern in _UNSUPPORTED_SUBTOPIC_PATTERNS):
            continue
        meaningful_tokens = _tokens(statement) - _TRIVIAL_SUBTOPIC_WORDS
        if meaningful_tokens and not meaningful_tokens.issubset(heading_tokens):
            return False
    return True


def _grounding_warnings(summary_text: str, takeaways: list[str], own_tokens: set[str], other_tokens: set[str]) -> list[str]:
    warnings = []
    statements = [part.strip() for part in re.split(r"(?<=[.!?])\s+", summary_text) if part.strip()] + takeaways
    for index, statement in enumerate(statements, start=1):
        statement_tokens = _tokens(statement)
        if len(statement_tokens) < 2:
            continue
        own_overlap = statement_tokens & own_tokens
        foreign_only = statement_tokens & (other_tokens - own_tokens)
        if not own_overlap:
            warnings.append(f"statement_{index}_has_no_topic_evidence_overlap")
        if len(foreign_only) >= 2 and len(foreign_only) > len(own_overlap):
            warnings.append(f"statement_{index}_resembles_other_topic_evidence")
    return list(dict.fromkeys(warnings))


def _validated_topic_summary(index: int, item: dict, topics: list[dict], evidence: list[tuple[dict, list[dict]]],
                             evidence_tokens: list[set[str]], derive: bool) -> dict:
    """Validate one topic's reply against its own evidence; the other topics' evidence (from the whole
    document, whichever call produced them) is used only to flag cross-topic contamination."""
    topic = topics[index]
    overview = str(item["overview"]).strip()
    raw_subsections = item.get("subsections")
    if derive:
        bound_subsections = _bind_derived_sections(raw_subsections, _evidence_text(evidence[index][1]))
    else:
        bound_subsections, _ = _bind_optional_subtopics(raw_subsections, list(topic.get("subtopics") or []))
    normalized_subsections = []
    seen_tokens = [_tokens(overview) - _TRIVIAL_SUBTOPIC_WORDS]
    for subtopic, subsection in bound_subsections:
        content = _normalized_subsection_content(subsection)
        if _is_low_value_subsection(subtopic, content):
            continue
        if derive:
            # A derived subsection must add material: drop one that repeats the overview or an earlier one.
            content_tokens = _tokens(_content_text(content)) - _TRIVIAL_SUBTOPIC_WORDS
            if len(content_tokens) >= 3 and any(
                    len(content_tokens & seen) >= DERIVED_SECTION_REDUNDANCY_RATIO * len(content_tokens)
                    for seen in seen_tokens):
                continue
            seen_tokens.append(content_tokens)
        # Derived sections get backend-owned IDs numbered after filtering, so they stay contiguous.
        subtopic_id = str(subtopic.get("subtopic_id") or f"{topic['topic_id']}_section_{len(normalized_subsections) + 1}")
        normalized_subsections.append({
            "subtopic_id": subtopic_id,
            "subtopic_name": str(subtopic.get("name") or subtopic_id),
            "content": content,
        })
    structured_text = " ".join([overview, *(_content_text(section["content"]) for section in normalized_subsections)])
    generated_tokens = _tokens(structured_text)
    if not generated_tokens or any(pattern in structured_text.lower() for pattern in _OBVIOUSLY_UNRELATED_PATTERNS):
        raise ValueError(f"Summary for topic {topic['topic_id']} is empty or obviously unrelated to its evidence.")
    own_tokens = evidence_tokens[index]
    overlap = generated_tokens & own_tokens
    required_overlap = 1 if len(generated_tokens) <= 4 else 2
    other_tokens = set().union(*(tokens for other_index, tokens in enumerate(evidence_tokens) if other_index != index))
    warnings = _grounding_warnings(
        overview, [_content_text(section["content"]) for section in normalized_subsections], own_tokens, other_tokens
    )
    if len(overlap) < required_overlap:
        warnings.insert(0, "low_lexical_support_from_topic_evidence")
    return {
        "topic_id": str(topic["topic_id"]),
        "topic_name": str(topic.get("name") or topic["topic_id"]),
        "overview": overview,
        "subsections": normalized_subsections,
        "grounding_warnings": list(dict.fromkeys(warnings)),
    }


def _validated_topic_summaries(raw_topics, topics: list[dict], evidence: list[tuple[dict, list[dict]]]) -> list[dict]:
    bound, _ = _bind_topic_responses(raw_topics, topics)
    evidence_tokens = [_tokens(_evidence_text(chunks)) for _topic, chunks in evidence]
    flags = _derive_flags(evidence)
    return [_validated_topic_summary(index, item, topics, evidence, evidence_tokens, flags[index])
            for index, item in enumerate(bound)]


def _usable_topic_items(raw_topics, requested_ids: list[str]) -> dict[str, dict]:
    """The reply's objects for requested topics that carry an overview, keyed by topic_id. Unlike
    _bind_topic_responses this keeps every usable topic of a partial reply: unknown IDs are ignored,
    and a topic returned twice or without an overview is treated as missing (retried, never guessed)."""
    by_id: dict[str, dict] = {}
    repeated: set[str] = set()
    for item in raw_topics if isinstance(raw_topics, list) else []:
        if not isinstance(item, dict):
            continue
        topic_id = str(item.get("topic_id") or "")
        if topic_id not in requested_ids:
            continue
        if topic_id in by_id:
            repeated.add(topic_id)
        by_id[topic_id] = item
    return {topic_id: item for topic_id, item in by_id.items()
            if topic_id not in repeated and str(item.get("overview") or "").strip()}


def _token_estimate(text: str) -> int:
    return len(text) // _CHARS_PER_TOKEN_ESTIMATE


def _fit_topic_evidence(document_id: str, topic: dict, chunks: list[dict], derive: bool, budget_tokens: int) -> list[dict]:
    """A topic whose evidence alone exceeds the prompt budget keeps evenly spaced chunks in source
    order (the whole topic stays represented) instead of letting Ollama cut the prompt's start."""
    if _token_estimate(_topic_prompt(document_id, [(topic, chunks)], derive)) <= budget_tokens:
        return chunks
    keep = len(chunks)
    while keep > 1:
        keep = max(1, keep * 3 // 4)
        selected = [chunks[round(i * (len(chunks) - 1) / max(1, keep - 1))] for i in range(keep)] if keep > 1 else chunks[:1]
        if _token_estimate(_topic_prompt(document_id, [(topic, selected)], derive)) <= budget_tokens:
            return selected
    return chunks[:1]


def _topic_batches(document_id: str, evidence: list[tuple[dict, list[dict]]],
                   derive: bool | list[bool]) -> tuple[list[list[int]], list[tuple[dict, list[dict]]], int]:
    """Group topic indexes (source order) into calls of at most SUMMARY_TOPICS_PER_CALL topics whose
    prompt fits the context left after the reserved output. Returns (batches, prompt evidence,
    number of topics whose evidence had to be sampled to fit). `derive` is per topic, or one bool for all."""
    flags = [derive] * len(evidence) if isinstance(derive, bool) else list(derive)
    budget = SUMMARY_NUM_CTX - SUMMARY_TOPICS_PER_CALL * SUMMARY_OUTPUT_TOKENS_PER_TOPIC
    prompt_evidence, trimmed = [], 0
    for (topic, chunks), flag in zip(evidence, flags):
        fitted = _fit_topic_evidence(document_id, topic, chunks, flag, budget)
        trimmed += len(fitted) != len(chunks)
        prompt_evidence.append((topic, fitted))
    batches: list[list[int]] = []
    for index in range(len(prompt_evidence)):
        current = batches[-1] if batches else None
        derived_full = flags[index] and sum(flags[i] for i in current or []) >= SUMMARY_DERIVED_TOPICS_PER_CALL
        if current and len(current) < SUMMARY_TOPICS_PER_CALL and not derived_full and _token_estimate(
                _topic_prompt(document_id, [prompt_evidence[i] for i in [*current, index]],
                              [flags[i] for i in [*current, index]])) <= budget:
            current.append(index)
        else:
            batches.append([index])
    return batches, prompt_evidence, trimmed


def _add_usage(total: dict, response) -> None:
    for key, value in _usage(response).items():
        if isinstance(value, (int, float)):
            total[key] = total.get(key, 0) + value


def _generate_topic_summaries(make_llm, document_id: str, topics: list[dict],
                              evidence: list[tuple[dict, list[dict]]]) -> tuple[list[dict], dict]:
    """Topic notes for every topic, in source order, a batch at a time. A batch's reply keeps every
    valid topic; only the topics it missed (omitted, duplicated, malformed JSON, failed validation,
    a raised model error) are asked for again, following _TOPIC_ATTEMPTS. `make_llm(options)` builds
    the model client for an attempt's sampling options. Nothing is returned unless every topic has
    validated notes."""
    flags = _derive_flags(evidence)   # decided from the full evidence, before any prompt sampling
    evidence_tokens = [_tokens(_evidence_text(chunks)) for _topic, chunks in evidence]
    batches, prompt_evidence, trimmed = _topic_batches(document_id, evidence, flags)
    validated: dict[int, dict] = {}
    usage: dict = {}
    calls = retries = 0
    errors: list[str] = []
    plain_fallback: list[str] = []   # derived-section topics that only succeeded without derived sections
    for batch in batches:
        pending = list(batch)
        for attempt, (scope, options) in enumerate(_TOPIC_ATTEMPTS):
            if not pending:
                break
            llm = make_llm(options)
            derive_allowed = scope != "single_plain"
            for group in ([pending] if scope == "batch" else [[index] for index in pending]):
                calls += 1
                retries += attempt > 0
                group_flags = [flags[index] and derive_allowed for index in group]
                requested_ids = [str(topics[index]["topic_id"]) for index in group]
                started = time.perf_counter()
                response, items, failure = None, {}, ""
                try:
                    response = llm.invoke(_topic_prompt(document_id, [prompt_evidence[index] for index in group],
                                                        group_flags))
                    _add_usage(usage, response)
                    items = _usable_topic_items(parse_json_object(response.content, "Summary").get("topics"),
                                                requested_ids)
                except Exception as error:   # malformed/truncated JSON or a raised model/runtime failure
                    failure = str(error)
                for index, derive in zip(group, group_flags):
                    item = items.get(str(topics[index]["topic_id"]))
                    if item is None:
                        continue
                    try:
                        validated[index] = _validated_topic_summary(index, item, topics, evidence, evidence_tokens,
                                                                    derive)
                    except ValueError as error:
                        errors.append(str(error))
                        continue
                    if flags[index] and not derive:
                        plain_fallback.append(str(topics[index]["topic_id"]))
                metadata = dict(getattr(response, "response_metadata", {}) or {})
                print(f"[summary] topic_call={calls} attempt={attempt + 1} scope={scope} "
                      f"topics_requested={len(group)} topics_valid={sum(index in validated for index in group)} "
                      f"derived_topics={sum(group_flags)} options={options or 'default'} "
                      f"done_reason={metadata.get('done_reason')} prompt_tokens={metadata.get('prompt_eval_count')} "
                      f"output_tokens={metadata.get('eval_count')} seconds={time.perf_counter() - started:.1f}"
                      + (f" error={failure[:200]}" if failure else ""))
                if failure:
                    errors.append(failure)
            pending = [index for index in pending if index not in validated]
        if pending:
            missing_ids = ", ".join(str(topics[index]["topic_id"]) for index in pending)
            detail = f" Last error: {errors[-1]}" if errors else ""
            raise ValueError(
                f"Summary model did not return valid notes for {len(pending)} of {len(topics)} topics "
                f"after {SUMMARY_TOPIC_ATTEMPTS} attempts: {missing_ids}.{detail}"
            )
    if plain_fallback:
        print(f"[summary] topics_without_derived_sections_after_retries={plain_fallback}")
    metrics = {"topic_calls": calls, "topic_retries": retries, "topic_batches": len(batches),
               "evidence_sampled_topics": trimmed, "plain_fallback_topics": plain_fallback}
    return [validated[index] for index in range(len(topics))], {**metrics, "usage": usage}


def _synthesis_prompt(document_id: str, topic_summaries: list[dict]) -> str:
    synthesis_evidence = [
        {key: item[key] for key in ("topic_id", "topic_name", "overview", "subsections")}
        for item in topic_summaries
    ]
    return render_prompt(
        "summary/document_synthesis.txt",
        document_id=document_id,
        topic_summaries=json.dumps(synthesis_evidence, ensure_ascii=False),
    )


def generate_document_summary(owner_id: str, document_id: str, model_id: str | None = None, regenerate: bool = False,
                              cache_only: bool = False) -> dict:
    total_started = time.perf_counter()
    document = get_indexed_document(owner_id, document_id)
    if not document:
        raise ValueError("Document not found.")
    topics = list(document.get("topics") or [])
    if not topics:
        raise ValueError("Document has no extracted topics to summarize.")
    selected_model = model_id or DEFAULT_GENERATION_MODEL
    runtime_model = resolve_generation_model(selected_model)
    identity = {
        "owner_id": owner_id, "document_id": document_id,
        "document_hash": str(document.get("hash") or ""),
        "topic_schema_version": int(document.get("topic_schema_version", 0)),
        "summary_version": SUMMARY_VERSION, "model_id": selected_model, "runtime_model": runtime_model,
    }
    if not regenerate:
        cached = get_compatible_summary(identity, accepted_summary_versions(topics))
        if cached:
            cached["cache_hit"] = True
            return cached
        if cache_only:
            # The screen only asks "does this summary exist?": answer without generating anything.
            return {"status": "not_generated", "document_id": document_id, "model_id": selected_model, "cache_hit": False}

    retrieval_started = time.perf_counter()
    evidence = [(topic, _summary_topic_evidence(document_id, topic, owner_id)) for topic in topics]
    evidence, cleanup_metrics = _prepared_evidence([(topic, chunks) for topic, chunks in evidence if chunks])
    topics = [topic for topic, _chunks in evidence]
    if any(cleanup_metrics.values()):
        print(f"[summary] document={document_id} evidence_cleanup={cleanup_metrics}")
    if not topics:
        raise ValueError("Document has no topics with meaningful indexed evidence.")
    retrieval_ms = round((time.perf_counter() - retrieval_started) * 1000)

    clients: dict = {}

    def make_llm(options: dict):
        # Same model, context window and output limit on every attempt (no model reload); only the
        # sampling options vary. One client per option set: without retries a single client serves
        # every topic batch and the synthesis.
        key = tuple(sorted(options.items()))
        if key not in clients:
            clients[key] = ChatOllama(model=runtime_model, format="json", num_ctx=SUMMARY_NUM_CTX,
                                      keep_alive=GENERATION_KEEP_ALIVE,
                                      num_predict=SUMMARY_TOPICS_PER_CALL * SUMMARY_OUTPUT_TOKENS_PER_TOPIC,
                                      **{"temperature": 0, **options})
        return clients[key]

    topic_started = time.perf_counter()
    topic_summaries, topic_metrics = _generate_topic_summaries(make_llm, document_id, topics, evidence)
    topic_ms = round((time.perf_counter() - topic_started) * 1000)

    synthesis_started = time.perf_counter()
    synthesis_response = make_llm({}).invoke(_synthesis_prompt(document_id, topic_summaries))
    final_summary = parse_json_object(synthesis_response.content, "Summary")
    if not str(final_summary.get("overview") or "").strip():
        raise ValueError("Summary model omitted the final overview.")
    final_takeaways = [str(value).strip() for value in final_summary.get("key_takeaways") or [] if str(value).strip()]
    if not 4 <= len(final_takeaways) <= 7:
        raise ValueError("Summary model must return 4 to 7 document-level key takeaways.")
    final_summary = {"overview": str(final_summary["overview"]).strip(), "key_takeaways": final_takeaways}
    synthesis_ms = round((time.perf_counter() - synthesis_started) * 1000)
    topic_usage = topic_metrics.pop("usage")
    metrics = {"chunk_retrieval_ms": retrieval_ms, "topic_generation_ms": topic_ms,
               "synthesis_ms": synthesis_ms, "llm_calls": topic_metrics["topic_calls"] + 1, **topic_metrics,
               **cleanup_metrics,
               "topic_generation_usage": topic_usage, "synthesis_usage": _usage(synthesis_response)}
    persistence_started = time.perf_counter()
    stored = save_summary(identity, topic_summaries, final_summary, metrics)
    persistence_ms = round((time.perf_counter() - persistence_started) * 1000)
    metrics["persistence_ms"] = persistence_ms
    metrics["total_ms"] = round((time.perf_counter() - total_started) * 1000)
    stored["metrics"] = metrics
    stored["cache_hit"] = False
    print(f"[summary] owner={owner_id} document={document_id} model={selected_model} " +
          " ".join(f"{key}={value}" for key, value in metrics.items() if key.endswith("_ms") or key == "llm_calls") +
          f" token_metrics={{'topic': {metrics['topic_generation_usage']}, 'synthesis': {metrics['synthesis_usage']}}}")
    return stored
