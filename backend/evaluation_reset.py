"""One-time clean evaluation reset for ONE account: removes everything that account generated or
planned, for every model, so the Qwen 2.5 7B / Gemma 3 12B case study starts from nothing.
Dry run by default; nothing here runs at startup.

    python -m backend.evaluation_reset --email learner@example.com                       # dry run
    python -m backend.evaluation_reset --email learner@example.com --apply \\
        --backup-dir BACKUPS --confirm learner@example.com                                # SQLite
    python -m backend.evaluation_reset --email learner@example.com --apply \\
        --backup-dir BACKUPS --confirm learner@example.com --postgres-backup-confirmed    # PostgreSQL

Removed (only rows of the selected account): summaries and summary jobs; flashcard sets and cards;
quizzes with their questions, options, explanations and validation logs; quiz attempts and answers
(learning progress is derived from these, so it resets with them); study plans, their materials
(deadlines, target dates), local study sessions and schedule runs; legacy planner tasks and blocks;
the local links from study sessions to Google Calendar events.

Kept: user accounts and logins; documents (indexed_documents, original files, chunks, embeddings,
the vector store); subjects; tutor conversations; availability, study preferences and the Google
Calendar connection (settings, not results); application configuration; every other account's data.
Google Calendar events are never deleted: only the local link rows go, so the app forgets them and
no later sync touches them (remove them in Google Calendar by hand if wanted).

--apply needs --confirm with the account's exact email (or id) and --backup-dir. It first writes a
JSON export of every row it will delete, reads it back and checks it; on SQLite it also writes a
full copy of the database through the online backup API and verifies it (integrity check and the
account's row counts). On PostgreSQL a full dump cannot be taken from here: run pg_dump first and
pass --postgres-backup-confirmed. The deletion runs in one transaction and is refused (nothing
deleted) if the data changed since the backup was written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from backend import db, quiz_store
from backend.evaluation_export import ExportError, find_account

_BATCH = 500

# (table, how its rows are selected), children before parents: the deletion order.
#   "owner"   -- owner_id = the account
#   "student" -- quiz_attempts.student_id = the account, or the attempt belongs to one of its quizzes
#   "attempt" -- attempt_id in the account's attempts
#   "quiz"    -- quiz_id in the account's quizzes
#   "owner+quiz" -- owner_id = the account, or quiz_id in its quizzes
TABLES = (
    ("quiz_attempt_answers", "attempt"),
    ("quiz_attempts", "student"),
    ("quiz_validation_events", "owner+quiz"),
    ("quiz_explanations", "owner+quiz"),
    ("quiz_options", "quiz"),
    ("quiz_questions", "quiz"),
    ("quizzes", "owner"),
    ("flashcards", "owner"),
    ("flashcard_sets", "owner"),
    ("summary_jobs", "owner"),
    ("document_summaries", "owner"),
    ("google_calendar_event_links", "owner"),
    ("schedule_runs", "owner"),
    ("study_sessions", "owner"),
    ("study_plan_materials", "owner"),
    ("study_plans", "owner"),
    ("study_blocks", "owner"),
    ("study_tasks", "owner"),
)

# Counted in the report so the operator sees they are untouched.
KEPT = ("users", "auth_sessions", "indexed_documents", "document_chunks", "subjects", "conversations",
        "availability_slots", "study_preferences", "google_calendar_connections")


class ResetRefused(Exception):
    """The reset cannot run safely (no confirmation, no backup, data changed)."""


def _backend() -> str:
    """The configured database backend (decides how the backup is taken)."""
    return db.selected_backend()


def _batches(values: list[str]):
    for start in range(0, len(values), _BATCH):
        yield values[start:start + _BATCH]


def _in(column: str, values: list[str]) -> tuple[str, tuple]:
    return f"{column} IN ({','.join('?' * len(values))})", tuple(values)


def _predicates(kind: str, owner_id: str, ids: dict, columns: set) -> list[tuple[str, tuple]]:
    """WHERE clauses (each run on its own) that together select a table's rows for the account."""
    clauses = []
    if kind in ("owner", "owner+quiz") and "owner_id" in columns:
        clauses.append(("owner_id = ?", (owner_id,)))
    if kind == "student" and "student_id" in columns:
        clauses.append(("student_id = ?", (owner_id,)))
    key = {"attempt": ("attempt_id", "attempt_ids"), "quiz": ("quiz_id", "quiz_ids"),
           "owner+quiz": ("quiz_id", "quiz_ids"), "student": ("quiz_id", "quiz_ids")}.get(kind)
    if key and key[0] in columns:
        column, name = key
        for batch in _batches(ids[name]):
            clause, params = _in(column, batch)
            if kind in ("owner+quiz",) and "owner_id" in columns:
                clause, params = f"{clause} AND owner_id <> ?", params + (owner_id,)
            if kind == "student" and "student_id" in columns:
                clause, params = f"{clause} AND student_id <> ?", params + (owner_id,)
            clauses.append((clause, params))
    return clauses


def find_rows(connection: db.Connection, owner_id: str) -> dict:
    """Every row the reset would delete, per table (read-only)."""
    columns = {table: set(db.table_columns(connection, table)) for table, _kind in TABLES}
    ids = {"quiz_ids": [], "attempt_ids": []}
    if "owner_id" in columns["quizzes"]:
        ids["quiz_ids"] = sorted(row["quiz_id"] for row in connection.execute(
            "SELECT quiz_id FROM quizzes WHERE owner_id = ?", (owner_id,)).fetchall())
    rows: dict[str, list[dict]] = {}
    # quiz_attempts first: the attempt ids decide quiz_attempt_answers.
    for table, kind in sorted(TABLES, key=lambda item: item[1] != "student"):
        if not columns[table]:
            rows[table] = []   # table does not exist on this database
            continue
        found = []
        for clause, params in _predicates(kind, owner_id, ids, columns[table]):
            found += [{name: row[name] for name in row.keys()}
                      for row in connection.execute(f"SELECT * FROM {table} WHERE {clause}", params).fetchall()]
        rows[table] = found
        if table == "quiz_attempts":
            ids["attempt_ids"] = sorted({row["attempt_id"] for row in found})
    return {"ids": ids, "rows": {table: rows[table] for table, _kind in TABLES}}


def _digest(rows: dict) -> str:
    canonical = {table: sorted(json.dumps(row, sort_keys=True, default=str) for row in table_rows)
                 for table, table_rows in rows.items()}
    return hashlib.sha256(json.dumps(canonical, sort_keys=True).encode("utf-8")).hexdigest()


def _kept_counts(connection: db.Connection, owner_id: str) -> dict:
    counts = {}
    for table in KEPT:
        columns = set(db.table_columns(connection, table))
        if not columns:
            continue
        column = "id" if table == "users" else "user_id" if table == "auth_sessions" else "owner_id"
        if column in columns:
            counts[table] = int(connection.execute(f"SELECT COUNT(*) AS n FROM {table} WHERE {column} = ?",
                                                   (owner_id,)).fetchone()["n"])
    return counts


def _backup_sqlite(source: Path, target: Path, owner_id: str, expected: dict) -> None:
    """Full copy through SQLite's online backup API, then verified: integrity check and the account's
    row count in every table the reset touches."""
    with closing(sqlite3.connect(source)) as live, closing(sqlite3.connect(target)) as copy:
        live.backup(copy)
        if copy.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise ResetRefused(f"the backup {target} failed its integrity check")
    copied = db.connect(str(target), backend=db.SQLITE)
    try:
        found = {table: len(table_rows) for table, table_rows in find_rows(copied, owner_id)["rows"].items()}
    finally:
        copied.close()
    if found != expected:
        raise ResetRefused(f"the backup {target} does not match the database")


def _confirmed(confirm: str | None, account: dict) -> bool:
    value = (confirm or "").strip()
    return bool(value) and (value.lower() == str(account["email"]).lower() or value == account["user_id"])


def run_reset(*, email: str | None = None, user_id: str | None = None, apply: bool = False,
              confirm: str | None = None, backup_dir: Path | None = None,
              postgres_backup_confirmed: bool = False, now: datetime | None = None) -> dict:
    """Dry run (default) or verified backup then one-transaction delete. Raises ResetRefused when unsafe."""
    backend = _backend()
    with quiz_store._connect() as connection:
        try:
            account = find_account(connection, email=email, user_id=user_id)
        except ExportError as error:
            raise ResetRefused(str(error)) from error
        owner_id = account["user_id"]
        plan = find_rows(connection, owner_id)
        kept = _kept_counts(connection, owner_id)
    counts = {table: len(table_rows) for table, table_rows in plan["rows"].items()}
    report = {"mode": "apply" if apply else "dry_run", "backend": backend, "account": account,
              "will_delete": counts, "total_rows": sum(counts.values()), "kept_for_account": kept,
              "google_calendar": "events in Google Calendar are not deleted; only local link rows are removed"}
    if not apply:
        return report
    if not _confirmed(confirm, account):
        raise ResetRefused(f"--apply needs --confirm {account['email']} (the account's exact email)")
    if backup_dir is None:
        raise ResetRefused("--apply needs --backup-dir: nothing is deleted without a backup")
    if backend == db.POSTGRES and not postgres_backup_confirmed:
        raise ResetRefused("PostgreSQL: take a pg_dump first, then pass --postgres-backup-confirmed")
    if not report["total_rows"]:
        return {**report, "deleted": {}, "backup": None}
    stamp = (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
    backup_dir.mkdir(parents=True, exist_ok=True)
    digest = _digest(plan["rows"])
    export_path = backup_dir / f"evaluation-reset-{stamp}.json"
    export_path.write_text(json.dumps({"created_at": stamp, "backend": backend, "account": account, "digest": digest,
                                       "counts": counts, "rows": plan["rows"]}, ensure_ascii=False, default=str, indent=1),
                           encoding="utf-8")
    written = json.loads(export_path.read_text(encoding="utf-8"))
    if {table: len(table_rows) for table, table_rows in written["rows"].items()} != counts or written["digest"] != digest:
        raise ResetRefused(f"the row backup {export_path} could not be verified")
    database_copy = None
    if backend == db.SQLITE:
        database_copy = backup_dir / f"{Path(quiz_store.DATABASE_PATH).stem}-before-evaluation-reset-{stamp}.db"
        _backup_sqlite(Path(quiz_store.DATABASE_PATH), database_copy, owner_id, counts)
    deleted = _delete(owner_id, digest)
    return {**report, "deleted": deleted,
            "backup": {"rows_json": str(export_path), "database_copy": str(database_copy) if database_copy else None}}


def _delete(owner_id: str, digest: str) -> dict:
    """One transaction; refused when the rows differ from the backed-up ones."""
    connection = quiz_store._connect()
    try:
        connection.begin_immediate()
        current = find_rows(connection, owner_id)
        if _digest(current["rows"]) != digest:
            raise ResetRefused("the data changed since the backup was written: run the reset again")
        columns = {table: set(db.table_columns(connection, table)) for table, _kind in TABLES}
        deleted = {}
        for table, kind in TABLES:
            deleted[table] = 0
            for clause, params in _predicates(kind, owner_id, current["ids"], columns[table]) if columns[table] else []:
                deleted[table] += connection.execute(f"DELETE FROM {table} WHERE {clause}", params).rowcount
        expected = {table: len(table_rows) for table, table_rows in current["rows"].items()}
        if deleted != expected:
            raise ResetRefused(f"deleted rows {deleted} differ from the plan {expected}: rolled back")
        connection.commit()
        return deleted
    except BaseException:
        connection.rollback()
        raise
    finally:
        connection.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    who = parser.add_mutually_exclusive_group(required=True)
    who.add_argument("--email", help="the account to reset (case-insensitive)")
    who.add_argument("--user-id", help="the account's id, instead of --email")
    parser.add_argument("--apply", action="store_true", help="delete (default: dry run, report only)")
    parser.add_argument("--confirm", help="with --apply: the account's exact email (or id), typed again")
    parser.add_argument("--backup-dir", type=Path, help="where the row export (and SQLite copy) are written")
    parser.add_argument("--postgres-backup-confirmed", action="store_true",
                        help="PostgreSQL only: a pg_dump of the database has been taken")
    args = parser.parse_args(argv)
    try:
        report = run_reset(email=args.email, user_id=args.user_id, apply=args.apply, confirm=args.confirm,
                           backup_dir=args.backup_dir, postgres_backup_confirmed=args.postgres_backup_confirmed)
    except ResetRefused as error:
        print(f"Refused: {error}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
