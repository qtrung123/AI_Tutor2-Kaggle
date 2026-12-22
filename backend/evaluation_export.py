"""Read-only export of one account's generated Summaries, Flashcards, Quizzes and RAG chat answers, by
document and model, for the five-model case study (Qwen 2.5 7B, Gemma 3 12B, Llama 3.1 8B, Mistral 7B
v0.3, Phi-3.5 Mini). JSON (complete) plus human-readable Markdown.

    python -m backend.evaluation_export --email learner@example.com --out exports/
    python -m backend.evaluation_export --email learner@example.com --document lecture.pdf --model gemma3-12b --out exports/

Only SELECTs: nothing is written to the database or the vector store, no store is initialized or
migrated, and no model is called. Every query is filtered by the selected account's owner_id; source
evidence is read from the same account's indexed chunks (and checked again per chunk), so an export
can never contain another user's data.

Generation duration is the stored `generation_total_ms` (retrieval + LLM calls + validation, up to
persistence) where recorded. Summaries keep their full metrics; Flashcard sets and Quizzes record
their timings since the evaluation-export change -- older ones report the duration as not recorded.

Chat answers are grouped under the model that actually produced them (messages.model_id, recorded from
the runtime reference the backend called), with response_ms (retrieval + generation) and, for streamed
answers, first_token_ms. Answers saved before the model was recorded are exported under "unknown". Each
answer has answer_source: "llm" (the model generated it), "fallback" (the fixed "I don't know" answer,
returned without calling any model: no retrieved context) or "unknown" (saved before this was recorded).
Fallback answers are counted separately and never enter a model's chat response-time statistics.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from backend import db, quiz_store

EXPORT_VERSION = 2   # 2: chat answers with their model and response time
UNKNOWN_MODEL = "unknown"
_EVIDENCE_PREVIEW_CHARS = 700


class ExportError(Exception):
    """The export cannot run (unknown account, unreadable data)."""


def _connect() -> db.Connection:
    return quiz_store._connect()   # the one application database; no schema initialization


def _has_table(connection: db.Connection, table: str) -> bool:
    return bool(db.table_columns(connection, table))


def _loads(value, default):
    try:
        return json.loads(value) if value else default
    except (TypeError, json.JSONDecodeError):
        return default


def find_account(connection: db.Connection, *, email: str | None = None, user_id: str | None = None) -> dict:
    if user_id:
        row = connection.execute("SELECT id, email, display_name FROM users WHERE id = ?", (user_id,)).fetchone()
    elif email:
        row = connection.execute("SELECT id, email, display_name FROM users WHERE lower(email) = lower(?)",
                                 (email.strip(),)).fetchone()
    else:
        raise ExportError("give the account: --email or --user-id")
    if not row:
        raise ExportError(f"no account matches {email or user_id!r}")
    return {"user_id": row["id"], "email": row["email"], "display_name": row["display_name"]}


# ---- evidence -----------------------------------------------------------------------------------

def _chunk_evidence(owner_id: str, document_id: str) -> dict[str, dict]:
    """chunk_id -> {chunk_id, chunk_index, page, text} for the owner's chunks of one document.
    Read through the vector store's plain get (no ownership migration, no embedding call)."""
    from backend import vector_store

    store = vector_store.get_vectorstore()
    result = store.get(where={"$and": [{"owner_id": owner_id}, {"document_id": document_id}]})
    evidence = {}
    for raw_id, content, metadata in zip(result.get("ids") or [], result.get("documents") or [],
                                         result.get("metadatas") or []):
        metadata = metadata or {}
        if metadata.get("owner_id") != owner_id:   # defence in depth: never another account's chunk
            continue
        entry = {"chunk_id": str(metadata.get("chunk_id") or raw_id), "chunk_index": metadata.get("chunk_index", metadata.get("chunk")),
                 "page": metadata.get("page_label", metadata.get("page")), "text": content}
        evidence[entry["chunk_id"]] = entry
        evidence.setdefault(str(raw_id), entry)
    return evidence


class _Evidence:
    """Resolves source chunk ids lazily, once per document; best effort (None when unavailable)."""

    def __init__(self, owner_id: str, enabled: bool):
        self.owner_id, self.enabled, self._by_document, self.errors = owner_id, enabled, {}, {}

    def resolve(self, document_id: str, chunk_ids: list) -> list[dict] | None:
        if not self.enabled or not chunk_ids:
            return [] if self.enabled else None
        if document_id not in self._by_document:
            try:
                self._by_document[document_id] = _chunk_evidence(self.owner_id, document_id)
            except Exception as error:   # vector store unavailable: ids are still exported
                self._by_document[document_id] = None
                self.errors[document_id] = f"{type(error).__name__}: {error}"
        chunks = self._by_document[document_id]
        if chunks is None:
            return None
        return [chunks.get(str(chunk_id)) or {"chunk_id": str(chunk_id), "text": None, "missing": True} for chunk_id in chunk_ids]


# ---- artifacts ----------------------------------------------------------------------------------

def _words(text) -> int:
    return len(re.findall(r"\S+", str(text or "")))


def _block_text(block: dict) -> str:
    if block.get("type") == "bullets":
        return " ".join(map(str, block.get("items") or []))
    if block.get("type") == "table":
        return " ".join(" ".join(map(str, row)) for row in [block.get("headers") or [], *(block.get("rows") or [])])
    return str(block.get("text") or "")


def _summaries(connection, owner_id: str) -> list[dict]:
    if not _has_table(connection, "document_summaries"):
        return []
    rows = connection.execute("SELECT * FROM document_summaries WHERE owner_id = ? ORDER BY document_id, created_at",
                              (owner_id,)).fetchall()
    out = []
    for row in rows:
        sections = _loads(row["topic_summaries_json"], [])
        final = _loads(row["final_summary_json"], {})
        metrics = _loads(row["metrics_json"], {})
        words = _words(final.get("overview")) + sum(_words(item) for item in final.get("key_takeaways") or []) + sum(
            _words(section.get("overview")) + sum(_words(_block_text(sub.get("content") or {})) for sub in section.get("subsections") or [])
            for section in sections)
        out.append({
            "artifact": "summary", "summary_id": row["summary_id"], "document_id": row["document_id"],
            "model_id": row["model_id"] or UNKNOWN_MODEL, "runtime_model": row["runtime_model"],
            "summary_version": row["summary_version"], "version_number": row["version_number"],
            "document_hash": row["document_hash"], "created_at": row["created_at"],
            "generation_duration_ms": metrics.get("generation_total_ms"),
            "counts": {"sections": len(sections), "blocks": sum(len(s.get("subsections") or []) for s in sections),
                       "key_takeaways": len(final.get("key_takeaways") or []), "words": words},
            "metrics": metrics,
            "source_evidence": "not recorded per section (the summary is generated from the whole document; "
                               "grounding warnings, if any, are in each section)",
            "final_summary": final, "sections": sections,
        })
    return out


def _flashcard_sets(connection, owner_id: str, evidence: _Evidence) -> list[dict]:
    if not _has_table(connection, "flashcard_sets"):
        return []
    columns = db.table_columns(connection, "flashcard_sets")
    sets = connection.execute("SELECT * FROM flashcard_sets WHERE owner_id = ? ORDER BY document_id, created_at",
                              (owner_id,)).fetchall()
    out = []
    for row in sets:
        cards = connection.execute(
            "SELECT * FROM flashcards WHERE set_id = ? AND owner_id = ? ORDER BY position, created_at, flashcard_id",
            (row["set_id"], owner_id)).fetchall()
        metrics = _loads(row["metrics_json"], {}) if "metrics_json" in columns else {}
        out.append({
            "artifact": "flashcards", "set_id": row["set_id"], "document_id": row["document_id"],
            "model_id": row["model_id"] or UNKNOWN_MODEL, "runtime_model": row["runtime_model"],
            "flashcard_version": row["flashcard_version"],
            "flashcard_language": row["flashcard_language"] if "flashcard_language" in columns else None,
            "document_hash": row["document_hash"], "created_at": row["created_at"],
            "generation_duration_ms": metrics.get("generation_total_ms"),
            "counts": {"cards": len(cards), "favorites": sum(1 for card in cards if card["is_favorite"])},
            "metrics": metrics,
            "cards": [{
                "position": card["position"], "flashcard_id": card["flashcard_id"], "front": card["front"], "back": card["back"],
                "is_favorite": bool(card["is_favorite"]),
                "source_chunk_ids": _loads(card["source_chunk_ids_json"], []),
                "source_evidence": evidence.resolve(row["document_id"], _loads(card["source_chunk_ids_json"], [])),
            } for card in cards],
        })
    return out


_QUIZ_METRIC_KEYS = ("status", "requested_count", "actual_count", "missing_count", "candidate_pool_size", "count_mode",
                     "difficulty_level", "generation_strategy", "type_distribution", "language", "llm_calls", "max_llm_calls",
                     "composition", "planner_version", "context", "generation_warnings")


def _quizzes(connection, owner_id: str, evidence: _Evidence, include_benchmark: bool) -> list[dict]:
    if not _has_table(connection, "quizzes"):
        return []
    rows = connection.execute("SELECT * FROM quizzes WHERE owner_id = ? ORDER BY document_id, created_at",
                              (owner_id,)).fetchall()
    out = []
    for row in rows:
        if row["benchmark_id"] and not include_benchmark:
            continue
        quiz = quiz_store._row_to_quiz(connection, row)
        plan = quiz.get("assessment_plan") or {}
        timings = plan.get("generation_timings_ms") or plan.get("timings_ms") or {}
        validation = plan.get("validation_results") or {}
        questions = []
        for position, question in enumerate(quiz.get("questions") or [], start=1):
            chunk_ids = question.get("source_chunk_ids") or []
            questions.append({**question, "position": position,
                              "source_evidence": evidence.resolve(row["document_id"], chunk_ids)})
        type_counts: dict[str, int] = {}
        for question in questions:
            type_counts[question.get("question_type") or "single_choice"] = type_counts.get(question.get("question_type") or "single_choice", 0) + 1
        out.append({
            "artifact": "quiz", "quiz_id": row["quiz_id"], "document_id": row["document_id"], "title": row["title"],
            "model_id": row["model_id"] or UNKNOWN_MODEL, "generation_model": plan.get("generation_model"),
            "flashcard_set_id": row["flashcard_set_id"], "benchmark_id": row["benchmark_id"],
            "difficulty": row["difficulty"], "document_hash": row["document_hash"], "created_at": row["created_at"],
            "is_active": bool(row["is_active"]),
            "generation_duration_ms": timings.get("generation_total_ms"),
            "counts": {"questions": len(questions), "by_type": type_counts,
                       "requested": plan.get("requested_count"), "actual": plan.get("actual_count", len(questions))},
            "metrics": {**{key: plan[key] for key in _QUIZ_METRIC_KEYS if key in plan},
                        "timings_ms": timings or None,
                        "validation_summary": {key: value for key, value in validation.items() if not isinstance(value, (list, dict))}},
            "question_evidence": plan.get("question_evidence"),
            "questions": questions,
        })
    return out


def _chat_answers(connection, owner_id: str) -> list[dict]:
    """Every assistant answer in the account's document conversations, with the student question it
    answered, its citations, the model that produced it and its timing (None where not recorded)."""
    if not (_has_table(connection, "conversations") and _has_table(connection, "messages")):
        return []
    columns = db.table_columns(connection, "messages")
    generation_columns = [column for column in ("model_id", "runtime_model", "response_ms", "first_token_ms") if column in columns]
    # The model the conversation is scoped to (NULL: an earlier conversation with no reliable model record).
    conversation_model = ("c.model_id AS conversation_model_id, "
                          if "model_id" in db.table_columns(connection, "conversations") else "")
    rows = connection.execute(
        "SELECT m.id, m.conversation_id, m.role, m.content, m.grounding_status, m.created_at, "
        + "".join(f"m.{column}, " for column in generation_columns)
        + conversation_model
        + "c.document_id AS conversation_document_id, c.title AS conversation_title "
        "FROM messages m JOIN conversations c ON c.id = m.conversation_id "
        "WHERE c.owner_id = ? AND c.document_id IS NOT NULL ORDER BY c.document_id, m.conversation_id, m.created_at",
        (owner_id,)).fetchall()
    citations: dict[str, list[dict]] = {}
    if _has_table(connection, "message_citations"):
        for row in connection.execute(
                "SELECT mc.message_id, mc.document_id, mc.page, mc.content FROM message_citations mc "
                "JOIN messages m ON m.id = mc.message_id JOIN conversations c ON c.id = m.conversation_id "
                "WHERE c.owner_id = ? ORDER BY mc.id", (owner_id,)).fetchall():
            citations.setdefault(row["message_id"], []).append(
                {"document_id": row["document_id"], "page": row["page"], "content": row["content"]})
    out, question = [], {}
    for row in rows:
        item = dict(row)
        if item["role"] == "user":
            question[item["conversation_id"]] = item["content"]
            continue
        runtime_model = item.get("runtime_model")
        model_id = item.get("model_id")
        out.append({
            "artifact": "chat", "message_id": item["id"], "conversation_id": item["conversation_id"],
            "conversation_title": item["conversation_title"], "document_id": item["conversation_document_id"],
            "conversation_model_id": item.get("conversation_model_id") or UNKNOWN_MODEL,
            "model_id": model_id or UNKNOWN_MODEL, "runtime_model": runtime_model,
            "llm_generated": (runtime_model is not None) if model_id else None,
            "answer_source": ("llm" if runtime_model else "fallback") if model_id else UNKNOWN_MODEL,
            "question": question.pop(item["conversation_id"], None), "answer": item["content"],
            "grounding_status": item["grounding_status"], "created_at": item["created_at"],
            "response_ms": item.get("response_ms"), "first_token_ms": item.get("first_token_ms"),
            "citations": citations.get(item["id"], []),
        })
    return out


def build_export(owner_id: str, *, account: dict | None = None, document_ids: list[str] | None = None,
                 model_ids: list[str] | None = None, include_benchmark: bool = False, resolve_evidence: bool = True,
                 now: datetime | None = None) -> dict:
    """The export dict for one account. `document_ids` / `model_ids` narrow it (None = all)."""
    evidence = _Evidence(owner_id, resolve_evidence)
    with _connect() as connection:
        titles = {}
        if _has_table(connection, "indexed_documents"):
            titles = {row["document_id"]: row["display_name"] for row in connection.execute(
                "SELECT document_id, display_name FROM indexed_documents WHERE owner_id = ?", (owner_id,)).fetchall()}
        artifacts = (_summaries(connection, owner_id) + _flashcard_sets(connection, owner_id, evidence)
                     + _quizzes(connection, owner_id, evidence, include_benchmark) + _chat_answers(connection, owner_id))
    wanted_documents = set(document_ids or []) or None
    wanted_models = set(model_ids or []) or None
    grouped: dict[str, dict[str, dict]] = {}
    for item in artifacts:
        if wanted_documents and item["document_id"] not in wanted_documents:
            continue
        if wanted_models and item["model_id"] not in wanted_models:
            continue
        model = grouped.setdefault(item["document_id"], {}).setdefault(
            item["model_id"], {"model_id": item["model_id"], "summaries": [], "flashcard_sets": [], "quizzes": [],
                               "chat_answers": []})
        model[{"summary": "summaries", "flashcards": "flashcard_sets", "quiz": "quizzes",
               "chat": "chat_answers"}[item["artifact"]]].append(item)
    documents = []
    for document_id in sorted(grouped):
        models = []
        for model_id in sorted(grouped[document_id]):
            model = grouped[document_id][model_id]
            model["counts"] = {"summaries": len(model["summaries"]), "flashcard_sets": len(model["flashcard_sets"]),
                               "flashcards": sum(item["counts"]["cards"] for item in model["flashcard_sets"]),
                               "quizzes": len(model["quizzes"]),
                               "quiz_questions": sum(item["counts"]["questions"] for item in model["quizzes"]),
                               "chat_answers": len(model["chat_answers"]),
                               "chat_fallback_answers": sum(1 for item in model["chat_answers"] if item["answer_source"] == "fallback")}
            # Model latency only: a fallback answer never called the model.
            timed = [item["response_ms"] for item in model["chat_answers"]
                     if item["answer_source"] == "llm" and isinstance(item["response_ms"], (int, float))]
            model["chat_response_ms"] = ({"answers_timed": len(timed), "mean": round(sum(timed) / len(timed)),
                                          "min": min(timed), "max": max(timed)} if timed else None)
            models.append(model)
        documents.append({"document_id": document_id, "title": titles.get(document_id, document_id), "models": models})
    return {
        "export_version": EXPORT_VERSION,
        "exported_at": (now or datetime.now(timezone.utc)).isoformat(),
        "account": account or {"user_id": owner_id},
        "filters": {"document_ids": sorted(wanted_documents or []), "model_ids": sorted(wanted_models or []),
                    "include_benchmark_quizzes": include_benchmark},
        "source_evidence": {"resolved": resolve_evidence, "unavailable_documents": evidence.errors},
        "documents": documents,
    }


# ---- Markdown -----------------------------------------------------------------------------------

def _ms(value) -> str:
    return f"{value / 1000:.1f} s ({value} ms)" if isinstance(value, (int, float)) else "not recorded"


def _md_evidence(lines: list[str], evidence, chunk_ids) -> None:
    if evidence is None:
        if chunk_ids:
            lines.append(f"  - Source chunks: {', '.join(map(str, chunk_ids))} (text not resolved)")
        return
    for item in evidence:
        text = re.sub(r"\s+", " ", str(item.get("text") or "")).strip()
        if len(text) > _EVIDENCE_PREVIEW_CHARS:
            text = text[:_EVIDENCE_PREVIEW_CHARS].rstrip() + " …"
        page = f", page {item['page']}" if item.get("page") not in (None, "") else ""
        lines.append(f"  - Source `{item['chunk_id']}`{page}: " + (f"> {text}" if text else "(chunk not found)"))


def _md_block(lines: list[str], block: dict) -> None:
    if block.get("type") == "bullets":
        lines.extend(f"- {item}" for item in block.get("items") or [])
    elif block.get("type") == "table":
        headers = block.get("headers") or []
        if headers:
            lines.append("| " + " | ".join(map(str, headers)) + " |")
            lines.append("|" + "---|" * len(headers))
        lines.extend("| " + " | ".join(map(str, row)) + " |" for row in block.get("rows") or [])
    else:
        lines.append(str(block.get("text") or ""))
    lines.append("")


def _md_summary(lines: list[str], summary: dict) -> None:
    lines += [f"#### Summary `{summary['summary_id']}` (version {summary['version_number']})", "",
              f"- Model: `{summary['model_id']}` (runtime `{summary['runtime_model']}`)",
              f"- Created: {summary['created_at']}", f"- Generation duration: {_ms(summary['generation_duration_ms'])}",
              f"- Counts: {summary['counts']['sections']} sections, {summary['counts']['blocks']} blocks, "
              f"{summary['counts']['key_takeaways']} key takeaways, {summary['counts']['words']} words",
              f"- LLM calls: {summary['metrics'].get('llm_calls', 'not recorded')}", ""]
    final = summary["final_summary"]
    if final.get("overview"):
        lines += ["**Overview**", "", str(final["overview"]), ""]
    if final.get("key_takeaways"):
        lines += ["**Key takeaways**", ""] + [f"- {item}" for item in final["key_takeaways"]] + [""]
    for section in summary["sections"]:
        lines += [f"**{section.get('topic_name', '')}**", ""]
        if section.get("overview"):
            lines += [str(section["overview"]), ""]
        for sub in section.get("subsections") or []:
            if sub.get("subtopic_name"):
                lines += [f"*{sub['subtopic_name']}*", ""]
            _md_block(lines, sub.get("content") or {})
        for warning in section.get("grounding_warnings") or []:
            lines += [f"> Grounding warning: {warning}", ""]


def _md_flashcards(lines: list[str], flashcard_set: dict) -> None:
    lines += [f"#### Flashcard set `{flashcard_set['set_id']}`", "",
              f"- Model: `{flashcard_set['model_id']}` (runtime `{flashcard_set['runtime_model']}`)",
              f"- Created: {flashcard_set['created_at']}",
              f"- Generation duration: {_ms(flashcard_set['generation_duration_ms'])}",
              f"- Cards: {flashcard_set['counts']['cards']}",
              f"- LLM calls: {flashcard_set['metrics'].get('llm_calls', 'not recorded')}", ""]
    for card in flashcard_set["cards"]:
        lines += [f"{card['position'] + 1}. **Q:** {card['front']}", f"   **A:** {card['back']}"]
        _md_evidence(lines, card["source_evidence"], card["source_chunk_ids"])
    lines.append("")


def _is_correct(option: str, index: int, question: dict) -> bool:
    letter = chr(ord("A") + index)
    answers = {str(answer).strip() for answer in (question.get("correct_answers") or [question.get("correct_answer")]) if answer is not None}
    return option.strip() in answers or letter in answers


def _md_quiz(lines: list[str], quiz: dict) -> None:
    counts = quiz["counts"]
    types = ", ".join(f"{name} {count}" for name, count in counts["by_type"].items())
    lines += [f"#### Quiz “{quiz['title']}” `{quiz['quiz_id']}`", "",
              f"- Model: `{quiz['model_id']}`" + (f" (built from flashcard set `{quiz['flashcard_set_id']}`)" if quiz["flashcard_set_id"] else ""),
              f"- Created: {quiz['created_at']}", f"- Generation duration: {_ms(quiz['generation_duration_ms'])}",
              f"- Questions: {counts['questions']}" + (f" (requested {counts['requested']})" if counts.get("requested") else "")
              + (f" — {types}" if types else ""),
              f"- LLM calls: {quiz['metrics'].get('llm_calls', 'not recorded')}", ""]
    for question in quiz["questions"]:
        lines += [f"{question['position']}. [{question.get('question_type', 'single_choice')}] {question['question']}"]
        for index, option in enumerate(question.get("options") or []):
            mark = "✅" if _is_correct(str(option), index, question) else "▫️"
            lines.append(f"   - {mark} {chr(ord('A') + index)}. {option}")
        answers = question.get("correct_answers") or [question.get("correct_answer")]
        lines.append(f"   - **Correct answer:** {'; '.join(map(str, answers))}")
        if question.get("blanks"):
            lines.append(f"   - **Blanks:** `{json.dumps(question['blanks'], ensure_ascii=False)}`")
        if question.get("explanation"):
            lines.append(f"   - **Explanation:** {question['explanation']}")
        _md_evidence(lines, question.get("source_evidence"), question.get("source_chunk_ids"))
    lines.append("")


def _md_chat(lines: list[str], answer: dict) -> None:
    generated = {"llm": "", "fallback": " (fallback answer, no model call)", UNKNOWN_MODEL: ""}[answer["answer_source"]]
    first_token = f", first token {_ms(answer['first_token_ms'])}" if answer.get("first_token_ms") is not None else ""
    lines += [f"#### Chat answer `{answer['message_id']}`", "",
              f"- Model: `{answer['model_id']}`" + (f" (runtime `{answer['runtime_model']}`)" if answer["runtime_model"] else "") + generated,
              f"- Conversation: {answer.get('conversation_title') or '(untitled)'} (chat of `{answer.get('conversation_model_id', UNKNOWN_MODEL)}`)",
              f"- Created: {answer['created_at']}", f"- Response time: {_ms(answer['response_ms'])}{first_token}",
              f"- Grounding: {answer['grounding_status'] or 'not recorded'}", "",
              f"**Question:** {answer['question'] or '(not found)'}", "", "**Answer:**", "", str(answer["answer"]), ""]
    for citation in answer["citations"]:
        text = re.sub(r"\s+", " ", str(citation.get("content") or "")).strip()
        if len(text) > _EVIDENCE_PREVIEW_CHARS:
            text = text[:_EVIDENCE_PREVIEW_CHARS].rstrip() + " …"
        lines.append(f"  - Cited page {citation.get('page')}: > {text}")
    lines.append("")


def render_markdown(export: dict, documents: list[dict] | None = None) -> str:
    account = export["account"]
    lines = ["# TutorFlow evaluation export", "",
             f"- Exported: {export['exported_at']}",
             f"- Account: {account.get('display_name') or ''} {('<' + account['email'] + '>') if account.get('email') else account.get('user_id')}",
             f"- Source evidence resolved: {'yes' if export['source_evidence']['resolved'] else 'no'}", ""]
    for document in documents if documents is not None else export["documents"]:
        lines += [f"## {document['title']}", "", f"Document id: `{document['document_id']}`", "",
                  "| Model | Summaries | Flashcard sets | Flashcards | Quizzes | Quiz questions | Chat answers (fallback) | Mean chat response (LLM answers) |",
                  "|---|---|---|---|---|---|---|---|"]
        lines += [f"| `{m['model_id']}` | {m['counts']['summaries']} | {m['counts']['flashcard_sets']} | {m['counts']['flashcards']} | "
                  f"{m['counts']['quizzes']} | {m['counts']['quiz_questions']} | {m['counts'].get('chat_answers', 0)} ({m['counts'].get('chat_fallback_answers', 0)}) | "
                  f"{_ms((m.get('chat_response_ms') or {}).get('mean'))} |" for m in document["models"]]
        lines.append("")
        for model in document["models"]:
            lines += [f"### Model `{model['model_id']}`", ""]
            for summary in model["summaries"]:
                _md_summary(lines, summary)
            for flashcard_set in model["flashcard_sets"]:
                _md_flashcards(lines, flashcard_set)
            for quiz in model["quizzes"]:
                _md_quiz(lines, quiz)
            for answer in model.get("chat_answers", []):
                _md_chat(lines, answer)
    return "\n".join(lines).rstrip() + "\n"


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-") or "item"


def write_export(export: dict, out_dir: Path) -> dict:
    """export.json + export.md, and one Markdown file per document and model under by-document/."""
    stamp = export["exported_at"][:19].replace(":", "").replace("-", "")
    root = out_dir / f"tutorflow-evaluation-{stamp}"
    root.mkdir(parents=True, exist_ok=False)
    (root / "export.json").write_text(json.dumps(export, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    (root / "export.md").write_text(render_markdown(export), encoding="utf-8")
    files = []
    for document in export["documents"]:
        for model in document["models"]:
            path = root / "by-document" / _slug(document["document_id"]) / f"{_slug(model['model_id'])}.md"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(render_markdown(export, [{**document, "models": [model]}]), encoding="utf-8")
            files.append(str(path))
    return {"directory": str(root), "json": str(root / "export.json"), "markdown": str(root / "export.md"), "per_model": files}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    who = parser.add_mutually_exclusive_group(required=True)
    who.add_argument("--email", help="the account to export (case-insensitive)")
    who.add_argument("--user-id", help="the account's id, instead of --email")
    parser.add_argument("--document", action="append", help="only this document id (repeatable)")
    parser.add_argument("--model", action="append", help="only this public model id, e.g. qwen-2.5-7b (repeatable)")
    parser.add_argument("--out", type=Path, required=True, help="directory the export folder is created in")
    parser.add_argument("--include-benchmark", action="store_true", help="also export admin benchmark quizzes")
    parser.add_argument("--no-evidence", action="store_true", help="export chunk ids only (skip reading chunk text)")
    args = parser.parse_args(argv)
    try:
        with _connect() as connection:
            account = find_account(connection, email=args.email, user_id=args.user_id)
        export = build_export(account["user_id"], account=account, document_ids=args.document, model_ids=args.model,
                              include_benchmark=args.include_benchmark, resolve_evidence=not args.no_evidence)
    except ExportError as error:
        print(f"Export refused: {error}", file=sys.stderr)
        return 2
    written = write_export(export, args.out)
    totals = {document["document_id"]: {model["model_id"]: model["counts"] for model in document["models"]}
              for document in export["documents"]}
    print(json.dumps({"written": written, "counts": totals,
                      "evidence_unavailable": export["source_evidence"]["unavailable_documents"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
