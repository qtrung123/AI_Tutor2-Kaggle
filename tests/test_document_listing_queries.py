"""PERF-2: listing documents on remote PostgreSQL costs one read and no writes, and stays owner-scoped.
Runs on tests/fake_postgres.py (no server needed).
"""

import io
import sqlite3
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from backend import auth_store, db, indexed_document_store, quiz_common, quiz_store
from fake_postgres import FakePsycopg


SECRET_URL = "postgresql://alice:s3cr3t-pw@db.private-host.example:5432/tutor?sslmode=require"
NOW = "2026-10-15T00:00:00+00:00"
WRITE_PREFIXES = ("INSERT", "UPDATE", "DELETE")


def _fake_table_columns(connection, table: str) -> set[str]:
    """The fake server is SQLite underneath and has no information_schema: read PRAGMA instead."""
    if table not in connection._columns:
        connection._columns[table] = {row[1] for row in connection._raw._db.execute(f"PRAGMA table_info({table})")}
    return set(connection._columns[table])


class DocumentListingTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        root = Path(self.temp_dir.name)
        self.backing = root / "postgres.db"
        self.fake = FakePsycopg(self.backing, reuse_connections=True)
        self.stack = ExitStack()
        for module in (auth_store, indexed_document_store, quiz_store):
            self.stack.enter_context(patch.object(module, "DATABASE_PATH", root / "local.db"))
        self.stack.enter_context(patch.object(db, "_announced", set()))
        self.stack.enter_context(patch("sys.stdout", io.StringIO()))
        self.stack.enter_context(self.fake.installed(SECRET_URL))
        self.stack.enter_context(patch.object(db, "table_columns", _fake_table_columns))
        self.addCleanup(db.close_pools)
        quiz_store.initialize_quiz_store()
        indexed_document_store.initialize_indexed_document_store()
        for user in ("alice", "bob"):
            self.sql("INSERT INTO users (id, display_name, email, password_hash, created_at) VALUES (?, ?, ?, 'x', ?)",
                     (user, user, f"{user}@example.com", NOW))

    def tearDown(self):
        db.close_pools()
        self.stack.close()
        self.temp_dir.cleanup()

    # -- helpers --------------------------------------------------------------------------------

    def sql(self, statement: str, params=()):
        with db.connect("unused.db") as connection:
            connection.execute(statement, params)

    def rows(self, statement: str, params=()) -> list[tuple]:
        raw = sqlite3.connect(self.backing)
        try:
            return raw.execute(statement, params).fetchall()
        finally:
            raw.close()

    def add_document(self, owner: str, document_id: str):
        indexed_document_store.upsert_indexed_document(owner, document_id, {
            "hash": f"hash-{document_id}", "chunks": 3, "path": f"/docs/{document_id}",
        })

    def add_quiz(self, owner: str, document_id: str, quiz_id: str, difficulty: str = "easy"):
        self.sql(
            "INSERT INTO quizzes (quiz_id, owner_id, document_id, title, difficulty, question_count, created_at, "
            "is_active, topic_id) VALUES (?, ?, ?, 'Quiz', ?, 12, ?, 1, 'document')",
            (quiz_id, owner, document_id, difficulty, NOW),
        )

    def add_attempt(self, owner: str, document_id: str, attempt_id: str, quiz_id: str | None, completed: bool):
        self.sql(
            "INSERT INTO quiz_attempts (attempt_id, quiz_id, document_id, difficulty, started_at, updated_at, "
            "completed, is_latest, student_id, topic_id) VALUES (?, ?, ?, 'easy', ?, ?, ?, 1, ?, 'document')",
            (attempt_id, quiz_id, document_id, NOW, NOW, int(completed), owner),
        )

    def list_and_count(self, owner: str = "alice") -> tuple[list[dict], list[str], list[str]]:
        self.fake.statements.clear()
        self.fake.round_trips.clear()
        listed = quiz_common.list_indexed_documents(owner)
        return listed, list(self.fake.statements), list(self.fake.round_trips)

    # -- tests ----------------------------------------------------------------------------------

    def test_listing_documents_is_one_read_and_no_writes(self):
        for index in range(10):
            self.add_document("alice", f"doc-{index}.pdf")
            self.add_quiz("alice", f"doc-{index}.pdf", f"quiz-{index}")
            self.add_attempt("alice", f"doc-{index}.pdf", f"done-{index}", f"quiz-{index}", completed=True)
        self.add_quiz("alice", "doc-0.pdf", "quiz-open", difficulty="medium")
        self.add_attempt("alice", "doc-0.pdf", "open", "quiz-open", completed=False)

        listed, statements, round_trips = self.list_and_count()

        self.assertEqual(len(listed), 10)
        self.assertEqual(len(statements), 1)
        self.assertFalse([s for s in statements if s.lstrip().upper().startswith(WRITE_PREFIXES)])
        self.assertEqual(round_trips, ["statement"])  # an autocommit read, no check/BEGIN/COMMIT
        # Listing never touches quizzes or attempts.
        self.assertEqual(self.rows("SELECT COUNT(*) FROM quizzes WHERE is_active = 1"), [(11,)])
        self.assertEqual(self.rows("SELECT COUNT(*) FROM quiz_attempts"), [(11,)])

    def test_response_structure_has_no_topic_metadata(self):
        self.add_document("alice", "doc.pdf")
        listed, _statements, _round_trips = self.list_and_count()
        self.assertEqual(listed, [{"id": "doc.pdf", "title": "doc.pdf", "chunks": 3, "hash": "hash-doc.pdf"}])

    def test_listing_is_owner_scoped(self):
        self.add_document("alice", "shared-name.pdf")
        self.add_document("bob", "shared-name.pdf")
        self.add_document("bob", "bob-only.pdf")
        self.assertEqual([d["id"] for d in quiz_common.list_indexed_documents("alice")], ["shared-name.pdf"])
        self.assertEqual(sorted(d["id"] for d in quiz_common.list_indexed_documents("bob")),
                         ["bob-only.pdf", "shared-name.pdf"])


if __name__ == "__main__":
    unittest.main()
