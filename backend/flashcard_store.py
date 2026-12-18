"""Owner-scoped persistence for grounded document flashcards (PostgreSQL or SQLite)."""

import json
from datetime import datetime, timezone
from uuid import uuid4

from backend import db
from backend.auth_store import initialize_auth_store
from config import DATABASE_PATH


def _connect(autocommit: bool = False) -> db.Connection:
    return db.connect(DATABASE_PATH, autocommit=autocommit)


def initialize_flashcard_store() -> None:
    initialize_auth_store()
    db.ensure_schema("flashcards", DATABASE_PATH, _initialize_schema)


def _initialize_schema(connection: db.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE IF NOT EXISTS flashcard_sets (
            set_id TEXT PRIMARY KEY, owner_id TEXT NOT NULL, document_id TEXT NOT NULL,
            document_hash TEXT NOT NULL,
            flashcard_version TEXT NOT NULL, model_id TEXT NOT NULL, runtime_model TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (owner_id) REFERENCES users(id)
        );
        CREATE INDEX IF NOT EXISTS idx_flashcard_set_identity ON flashcard_sets(
            owner_id, document_id, document_hash,
            flashcard_version, model_id, runtime_model, created_at DESC
        );
        CREATE TABLE IF NOT EXISTS flashcards (
            flashcard_id TEXT PRIMARY KEY, set_id TEXT NOT NULL, owner_id TEXT NOT NULL,
            document_id TEXT NOT NULL, front TEXT NOT NULL, back TEXT NOT NULL,
            source_chunk_ids_json TEXT NOT NULL DEFAULT '[]', is_favorite INTEGER NOT NULL DEFAULT 0,
            position INTEGER NOT NULL, created_at TEXT NOT NULL,
            FOREIGN KEY (set_id) REFERENCES flashcard_sets(set_id) ON DELETE CASCADE,
            FOREIGN KEY (owner_id) REFERENCES users(id)
        );
        CREATE INDEX IF NOT EXISTS idx_flashcards_owner_document
            ON flashcards(owner_id, document_id, position, created_at);
        """
    )
    # Additive migration: flashcard_language distinguishes cached sets by requested study
    # language (Auto/English/Vietnamese) so one language's cache is never served for another.
    db.add_column(connection, "flashcard_sets", "flashcard_language", "TEXT NOT NULL DEFAULT 'auto'")
    # Additive migration: the generation metrics of the set (timings, LLM calls), for evaluation
    # exports. '{}' = not recorded (every set saved before this existed).
    db.add_column(connection, "flashcard_sets", "metrics_json", "TEXT NOT NULL DEFAULT '{}'")


def _card(row) -> dict:
    return {
        "flashcard_id": row["flashcard_id"], "set_id": row["set_id"], "owner_id": row["owner_id"],
        "document_id": row["document_id"], "front": row["front"], "back": row["back"],
        "source_chunk_ids": json.loads(row["source_chunk_ids_json"] or "[]"),
        "is_favorite": bool(row["is_favorite"]), "created_at": row["created_at"],
    }


def get_compatible_flashcards(identity: dict) -> dict | None:
    initialize_flashcard_store()
    with _connect() as connection:
        rows = connection.execute(
            """SELECT * FROM flashcard_sets WHERE owner_id=? AND document_id=? AND document_hash=?
               AND flashcard_version=? AND model_id=? AND runtime_model=? AND flashcard_language=?
               ORDER BY created_at DESC LIMIT 1""",
            (identity["owner_id"], identity["document_id"], identity["document_hash"],
             identity["flashcard_version"], identity["model_id"],
             identity["runtime_model"], identity.get("flashcard_language") or "auto"),
        ).fetchall()
        target = rows[0] if rows else None
        if not target:
            return None
        cards = connection.execute(
            "SELECT * FROM flashcards WHERE set_id=? AND owner_id=? ORDER BY position, created_at, flashcard_id",
            (target["set_id"], identity["owner_id"]),
        ).fetchall()
    return {"set_id": target["set_id"], "created_at": target["created_at"], "cards": [_card(row) for row in cards]}


def save_flashcards(identity: dict, cards: list[dict], metrics: dict | None = None) -> dict:
    initialize_flashcard_store()
    set_id, created_at = str(uuid4()), datetime.now(timezone.utc).isoformat()
    with _connect() as connection:
        connection.execute(
            """INSERT INTO flashcard_sets (set_id, owner_id, document_id, document_hash,
               flashcard_version, model_id, runtime_model, created_at, flashcard_language, metrics_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (set_id, identity["owner_id"], identity["document_id"], identity["document_hash"],
             identity["flashcard_version"], identity["model_id"], identity["runtime_model"], created_at,
             identity.get("flashcard_language") or "auto", json.dumps(metrics or {}, default=str)),
        )
        for position, card in enumerate(cards):
            card_id = card.get("flashcard_id") or str(uuid4())
            connection.execute(
                """INSERT INTO flashcards (flashcard_id, set_id, owner_id, document_id, front, back,
                   source_chunk_ids_json, is_favorite, position, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (card_id, set_id, identity["owner_id"], identity["document_id"], card["front"],
                 card["back"], json.dumps(card.get("source_chunk_ids") or []), int(card.get("is_favorite", False)),
                 position, created_at),
            )
    return {"set_id": set_id, "created_at": created_at, "cards": list_flashcards(identity["owner_id"], identity["document_id"], set_id)}


def list_flashcards(owner_id: str, document_id: str, set_id: str | None = None,
                    model_id: str | None = None) -> list[dict]:
    """The cards of one set: `set_id`, else the document's newest set. With `model_id`, only a set
    that model generated: the newest one of that model, or `set_id` only if that model made it
    (otherwise nothing) -- one model's quiz never reads another model's flashcards."""
    initialize_flashcard_store()
    with _connect() as connection:
        if not set_id:
            model_filter, params = ("AND model_id=?", (owner_id, document_id, model_id)) if model_id else ("", (owner_id, document_id))
            row = connection.execute(
                f"SELECT set_id FROM flashcard_sets WHERE owner_id=? AND document_id=? {model_filter} "
                "ORDER BY created_at DESC LIMIT 1",
                params,
            ).fetchone()
            set_id = row["set_id"] if row else None
        elif model_id:
            row = connection.execute(
                "SELECT set_id FROM flashcard_sets WHERE set_id=? AND owner_id=? AND document_id=? AND model_id=?",
                (set_id, owner_id, document_id, model_id),
            ).fetchone()
            set_id = row["set_id"] if row else None
        if not set_id:
            return []
        rows = connection.execute(
            "SELECT * FROM flashcards WHERE owner_id=? AND document_id=? AND set_id=? ORDER BY position, created_at, flashcard_id",
            (owner_id, document_id, set_id),
        ).fetchall()
    return [_card(row) for row in rows]


def add_flashcard(owner_id: str, document_id: str, set_id: str, card: dict) -> dict:
    initialize_flashcard_store()
    created_at, card_id = datetime.now(timezone.utc).isoformat(), str(uuid4())
    with _connect() as connection:
        owned_set = connection.execute(
            "SELECT 1 FROM flashcard_sets WHERE set_id=? AND owner_id=? AND document_id=?", (set_id, owner_id, document_id)
        ).fetchone()
        if not owned_set:
            raise ValueError("Flashcard set not found.")
        position = connection.execute("SELECT COALESCE(MAX(position), -1) + 1 FROM flashcards WHERE set_id=?", (set_id,)).fetchone()[0]
        connection.execute(
            """INSERT INTO flashcards (flashcard_id,set_id,owner_id,document_id,front,back,
               source_chunk_ids_json,is_favorite,position,created_at) VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (card_id, set_id, owner_id, document_id, card["front"], card["back"],
             json.dumps(card.get("source_chunk_ids") or []), int(card.get("is_favorite", False)), position, created_at),
        )
        row = connection.execute("SELECT * FROM flashcards WHERE flashcard_id=?", (card_id,)).fetchone()
    return _card(row)


def update_flashcard(owner_id: str, document_id: str, flashcard_id: str, changes: dict) -> dict:
    initialize_flashcard_store()
    allowed = {"front", "back", "is_favorite"}
    fields = [(key, changes[key]) for key in allowed if key in changes]
    if not fields:
        raise ValueError("No flashcard changes supplied.")
    values = [int(value) if key == "is_favorite" else str(value).strip() for key, value in fields]
    if any(key in {"front", "back"} and not value for (key, _), value in zip(fields, values)):
        raise ValueError("Flashcard front and back cannot be empty.")
    with _connect() as connection:
        cursor = connection.execute(
            f"UPDATE flashcards SET {', '.join(f'{key}=?' for key, _ in fields)} WHERE flashcard_id=? AND owner_id=? AND document_id=?",
            (*values, flashcard_id, owner_id, document_id),
        )
        if not cursor.rowcount:
            raise ValueError("Flashcard not found.")
        row = connection.execute("SELECT * FROM flashcards WHERE flashcard_id=?", (flashcard_id,)).fetchone()
    return _card(row)


def delete_flashcard(owner_id: str, document_id: str, flashcard_id: str) -> None:
    initialize_flashcard_store()
    with _connect() as connection:
        cursor = connection.execute(
            "DELETE FROM flashcards WHERE flashcard_id=? AND owner_id=? AND document_id=?",
            (flashcard_id, owner_id, document_id),
        )
        if not cursor.rowcount:
            raise ValueError("Flashcard not found.")


def delete_document_flashcards(owner_id: str, document_id: str) -> None:
    initialize_flashcard_store()
    with _connect() as connection:
        connection.execute("DELETE FROM flashcards WHERE owner_id=? AND document_id=?", (owner_id, document_id))
        connection.execute("DELETE FROM flashcard_sets WHERE owner_id=? AND document_id=?", (owner_id, document_id))


def count_latest_flashcards(owner_id: str, model_id: str | None = None) -> dict[str, int]:
    """document_id -> usable cards (non-empty front and back) in that document's newest set, for every
    document of this owner that has one: the same set list_flashcards(owner, document, model_id=...)
    reads. With `model_id`, the newest set THAT model generated (other models' sets never count). One query."""
    initialize_flashcard_store()
    set_model = "AND s.model_id = ?" if model_id else ""
    newest_model = "AND n.model_id = s.model_id" if model_id else ""
    with _connect(autocommit=True) as connection:
        rows = connection.execute(
            f"""
            SELECT c.document_id, COUNT(*) AS card_count
            FROM flashcards c
            JOIN flashcard_sets s ON s.set_id = c.set_id AND s.owner_id = c.owner_id
            WHERE c.owner_id=? AND TRIM(c.front) <> '' AND TRIM(c.back) <> '' {set_model}
              AND s.created_at = (SELECT MAX(n.created_at) FROM flashcard_sets n
                                  WHERE n.owner_id = s.owner_id AND n.document_id = s.document_id {newest_model})
            GROUP BY c.document_id
            """,
            (owner_id, model_id) if model_id else (owner_id,),
        ).fetchall()
    return {row["document_id"]: int(row["card_count"]) for row in rows}


def get_latest_flashcard_set_info(owner_id: str, document_id: str, document_hash: str,
                                  flashcard_version: str, model_id: str | None = None) -> dict | None:
    """The newest flashcard set generated from the document's CURRENT content and card format, with
    its current card count (user-added and deleted cards included) -- by `model_id` only when given,
    by any model otherwise (the Study Planner's model-agnostic view). Never loads card bodies."""
    initialize_flashcard_store()
    model_sql = " AND s.model_id=?" if model_id else ""
    with _connect(autocommit=True) as connection:  # one read: no BEGIN/COMMIT round trips
        row = connection.execute(
            f"""
            SELECT s.set_id, s.model_id, s.created_at,
                   (SELECT COUNT(*) FROM flashcards c WHERE c.set_id = s.set_id AND c.owner_id = s.owner_id) AS card_count
            FROM flashcard_sets s
            WHERE s.owner_id=? AND s.document_id=? AND s.document_hash=? AND s.flashcard_version=?{model_sql}
            ORDER BY s.created_at DESC, s.set_id DESC LIMIT 1
            """,
            (owner_id, document_id, document_hash, flashcard_version, *((model_id,) if model_id else ())),
        ).fetchone()
    return dict(row) if row else None
