"""Backup-first, dry-run-by-default removal of legacy quiz data whose generation model is unknown.

Model-isolated learning keeps every quiz under the model that generated it (quizzes.model_id, filled
for older quizzes only from reliable metadata by quiz_store._backfill_quiz_models). A quiz left with
model_id NULL cannot be shown under any model, so it -- with its dependent attempts, answers,
validation logs and explanations -- can be removed with this tool. Nothing here runs at startup.

    python -m backend.legacy_model_cleanup                                   # dry run: report only
    python -m backend.legacy_model_cleanup --apply --backup-dir BACKUPS      # SQLite
    python -m backend.legacy_model_cleanup --apply --backup-dir BACKUPS --postgres-backup-confirmed

Always kept:
- PDFs, chunks and embeddings (never read or touched), summaries and flashcard sets (they always
  record their model), and every quiz with a known model and its attempts;
- benchmark quizzes (admin data, kept out of learner views already);
- study sessions, never modified, and any unknown-model quiz or attempt a study session refers to
  (artifact_id, or a combined session step's artifact_id / attempt_id): it is reported as protected.

--apply first writes a JSON export of every row it will delete (both backends) and, on SQLite, a full
verified copy of the database file. On PostgreSQL a full dump cannot be taken from here: run pg_dump
first and pass --postgres-backup-confirmed. The deletion then runs in one transaction and is refused
if the data changed since the export.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from backend import db, quiz_store

# Rows removed per table, children first, with the column holding the parent key.
_DEPENDENTS = (
    ("quiz_attempt_answers", "attempt_id", "attempt_ids"),
    ("quiz_attempts", "attempt_id", "attempt_ids"),
    ("quiz_validation_events", "quiz_id", "quiz_ids"),
    ("quiz_explanations", "quiz_id", "quiz_ids"),
    ("quiz_options", "quiz_id", "quiz_ids"),
    ("quiz_questions", "quiz_id", "quiz_ids"),
    ("quizzes", "quiz_id", "quiz_ids"),
)


class CleanupRefused(Exception):
    """The cleanup cannot run safely (no backup, data changed, unknown backend state)."""


def _backend() -> str:
    """The configured database backend (decides how the backup is taken)."""
    return db.selected_backend()


def _session_references(connection: db.Connection) -> tuple[set[str], set[str]]:
    """(quiz ids, attempt ids) any study session refers to; never modified by this tool."""
    columns = db.table_columns(connection, "study_sessions")
    if not columns:
        return set(), set()
    quiz_ids, attempt_ids = set(), set()
    select = "SELECT artifact_id" + (", steps_json" if "steps_json" in columns else "") + " FROM study_sessions"
    for row in connection.execute(select).fetchall():
        if row["artifact_id"]:
            quiz_ids.add(row["artifact_id"])
        try:
            steps = json.loads(row["steps_json"]) if "steps_json" in columns and row["steps_json"] else []
        except json.JSONDecodeError:
            steps = []
        for step in steps if isinstance(steps, list) else []:
            if isinstance(step, dict):
                quiz_ids.update(value for value in (step.get("artifact_id"),) if value)
                attempt_ids.update(value for value in (step.get("attempt_id"),) if value)
    return quiz_ids, attempt_ids


# Ids per statement: below SQLite's oldest variable limit (999) and PostgreSQL's (65535).
_BATCH = 500


def _batches(values: list[str]):
    for start in range(0, len(values), _BATCH):
        yield values[start:start + _BATCH]


def _in(column: str, values: list[str]) -> tuple[str, tuple]:
    return f"{column} IN ({','.join('?' * len(values))})", tuple(values)


def _rows_where_in(connection: db.Connection, select: str, column: str, values: list[str]) -> list:
    """`select` + WHERE column IN values, in batches."""
    rows = []
    for batch in _batches(values):
        clause, params = _in(column, batch)
        rows.extend(connection.execute(f"{select} WHERE {clause}", params).fetchall())
    return rows


def find_unattributed(connection: db.Connection) -> dict:
    """What a cleanup would remove and what it keeps on purpose. Read-only."""
    session_quizzes, session_attempts = _session_references(connection)
    rows = connection.execute(
        "SELECT quiz_id, owner_id, document_id, title, created_at FROM quizzes "
        "WHERE model_id IS NULL AND benchmark_id IS NULL ORDER BY created_at"
    ).fetchall()
    unknown = [{name: row[name] for name in row.keys()} for row in rows]
    # A quiz is protected when a study session refers to it or to one of its attempts.
    attempts_by_quiz: dict[str, list[str]] = {}
    for row in _rows_where_in(connection, "SELECT attempt_id, quiz_id FROM quiz_attempts", "quiz_id",
                              [quiz["quiz_id"] for quiz in unknown]):
        attempts_by_quiz.setdefault(row["quiz_id"], []).append(row["attempt_id"])
    protected = [quiz for quiz in unknown if quiz["quiz_id"] in session_quizzes
                 or session_attempts & set(attempts_by_quiz.get(quiz["quiz_id"], []))]
    protected_ids = {quiz["quiz_id"] for quiz in protected}
    removable = [quiz for quiz in unknown if quiz["quiz_id"] not in protected_ids]
    quiz_ids = [quiz["quiz_id"] for quiz in removable]
    attempt_ids = [attempt for quiz_id in quiz_ids for attempt in attempts_by_quiz.get(quiz_id, [])]
    # Attempts that belong to no existing quiz (pre-quiz_id imports, or a quiz deleted without them):
    # no model can be known for them.
    orphan_rows = connection.execute(
        "SELECT attempt_id FROM quiz_attempts a WHERE a.quiz_id IS NULL "
        "OR NOT EXISTS (SELECT 1 FROM quizzes q WHERE q.quiz_id = a.quiz_id)"
    ).fetchall()
    orphan_attempts = [row["attempt_id"] for row in orphan_rows if row["attempt_id"] not in session_attempts]
    protected_orphans = [row["attempt_id"] for row in orphan_rows if row["attempt_id"] in session_attempts]
    # Explanations cached before they were keyed by quiz (quiz_id NULL) are unreachable now.
    stale_explanations = connection.execute(
        "SELECT COUNT(*) AS n FROM quiz_explanations WHERE quiz_id IS NULL").fetchone()["n"]
    return {
        "quizzes": removable,
        "quiz_ids": quiz_ids,
        "attempt_ids": attempt_ids + orphan_attempts,
        "orphan_attempt_ids": orphan_attempts,
        "protected_quizzes": protected,
        "protected_attempt_ids": protected_orphans,
        "stale_explanations": int(stale_explanations),
        "counts": _dependent_counts(connection, quiz_ids, attempt_ids + orphan_attempts),
    }


def _dependent_counts(connection: db.Connection, quiz_ids: list[str], attempt_ids: list[str]) -> dict:
    keys = {"quiz_ids": quiz_ids, "attempt_ids": attempt_ids}
    counts = {}
    for table, column, key in _DEPENDENTS:
        counts[table] = sum(
            int(connection.execute(f"SELECT COUNT(*) AS n FROM {table} WHERE {_in(column, batch)[0]}",
                                   tuple(batch)).fetchone()["n"])
            for batch in _batches(keys[key]))
    counts["quiz_explanations"] += connection.execute(
        "SELECT COUNT(*) AS n FROM quiz_explanations WHERE quiz_id IS NULL").fetchone()["n"]
    return {table: int(count) for table, count in counts.items()}


def _export_rows(connection: db.Connection, plan: dict) -> dict:
    keys = {"quiz_ids": plan["quiz_ids"], "attempt_ids": plan["attempt_ids"]}
    export = {}
    for table, column, key in _DEPENDENTS:
        rows = _rows_where_in(connection, f"SELECT * FROM {table}", column, keys[key])
        export[table] = [{name: row[name] for name in row.keys()} for row in rows]
    export["quiz_explanations"] += [
        {name: row[name] for name in row.keys()}
        for row in connection.execute("SELECT * FROM quiz_explanations WHERE quiz_id IS NULL").fetchall()
    ]
    return export


def _backup_sqlite(source: Path, target: Path) -> None:
    """Full copy through SQLite's online backup API, then verified (integrity + quiz count)."""
    with closing(sqlite3.connect(source)) as live, closing(sqlite3.connect(target)) as copy:
        live.backup(copy)
        if copy.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise CleanupRefused(f"the backup {target} failed its integrity check")
        if copy.execute("SELECT COUNT(*) FROM quizzes").fetchone()[0] != live.execute("SELECT COUNT(*) FROM quizzes").fetchone()[0]:
            raise CleanupRefused(f"the backup {target} does not match the database")


def run_cleanup(*, apply: bool = False, backup_dir: Path | None = None,
                postgres_backup_confirmed: bool = False, now: datetime | None = None) -> dict:
    """Dry run (default) or backup-then-delete. Returns the report; raises CleanupRefused when unsafe."""
    quiz_store.initialize_quiz_store()   # columns + the one-time model backfill, never a deletion
    backend = _backend()
    with quiz_store._connect() as connection:
        plan = find_unattributed(connection)
    report = {"mode": "apply" if apply else "dry_run", "backend": backend,
              "quizzes": len(plan["quiz_ids"]), "attempts": len(plan["attempt_ids"]),
              "orphan_attempts": len(plan["orphan_attempt_ids"]), "stale_explanations": plan["stale_explanations"],
              "rows": plan["counts"], "protected_quizzes": [quiz["quiz_id"] for quiz in plan["protected_quizzes"]],
              "protected_attempts": plan["protected_attempt_ids"],
              "quiz_list": [{key: quiz[key] for key in ("quiz_id", "owner_id", "document_id", "title", "created_at")}
                            for quiz in plan["quizzes"]]}
    if not apply:
        return report
    if not any(plan["counts"].values()):
        return {**report, "deleted": {}, "backup": None}
    if backup_dir is None:
        raise CleanupRefused("--apply needs --backup-dir: nothing is deleted without a backup")
    if backend == db.POSTGRES and not postgres_backup_confirmed:
        raise CleanupRefused("PostgreSQL: take a pg_dump first, then pass --postgres-backup-confirmed")
    stamp = (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")
    backup_dir.mkdir(parents=True, exist_ok=True)
    export_path = backup_dir / f"legacy-model-cleanup-{stamp}.json"
    with quiz_store._connect() as connection:
        export = _export_rows(connection, plan)
    export_path.write_text(json.dumps({"created_at": stamp, "backend": backend, "plan": report, "rows": export},
                                      ensure_ascii=False, default=str, indent=1), encoding="utf-8")
    database_copy = None
    if backend == db.SQLITE:
        database_copy = backup_dir / f"{Path(quiz_store.DATABASE_PATH).stem}-before-legacy-cleanup-{stamp}.db"
        _backup_sqlite(Path(quiz_store.DATABASE_PATH), database_copy)
    deleted = _delete(plan)
    return {**report, "deleted": deleted,
            "backup": {"rows_json": str(export_path), "database_copy": str(database_copy) if database_copy else None}}


def _delete(plan: dict) -> dict:
    """One transaction; refused when what would be deleted differs from the exported plan."""
    keys = {"quiz_ids": plan["quiz_ids"], "attempt_ids": plan["attempt_ids"]}
    connection = quiz_store._connect()
    try:
        connection.begin_immediate()
        current = find_unattributed(connection)
        if (sorted(current["quiz_ids"]) != sorted(plan["quiz_ids"])
                or sorted(current["attempt_ids"]) != sorted(plan["attempt_ids"])
                or current["counts"] != plan["counts"]):
            raise CleanupRefused("the data changed since the backup was written: run the cleanup again")
        deleted = {}
        for table, column, key in _DEPENDENTS:
            for batch in _batches(keys[key]):
                clause, params = _in(column, batch)
                deleted[table] = deleted.get(table, 0) + connection.execute(
                    f"DELETE FROM {table} WHERE {clause}", params).rowcount
        stale = connection.execute("DELETE FROM quiz_explanations WHERE quiz_id IS NULL").rowcount
        deleted["quiz_explanations"] = deleted.get("quiz_explanations", 0) + stale
        connection.commit()
        return deleted
    except BaseException:
        connection.rollback()
        raise
    finally:
        connection.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--apply", action="store_true", help="delete (default: dry run, report only)")
    parser.add_argument("--backup-dir", type=Path, help="where the row export (and SQLite copy) are written")
    parser.add_argument("--postgres-backup-confirmed", action="store_true",
                        help="PostgreSQL only: a pg_dump of the database has been taken")
    args = parser.parse_args(argv)
    try:
        report = run_cleanup(apply=args.apply, backup_dir=args.backup_dir,
                             postgres_backup_confirmed=args.postgres_backup_confirmed)
    except CleanupRefused as error:
        print(f"Refused: {error}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
