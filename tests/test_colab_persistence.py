"""Google Drive persistence of the Colab launcher (state cell of AI_Tutor_Colab_Demo (1).ipynb).

The real cell source runs against temporary folders and real SQLite databases; Google Drive is a plain
temporary directory. Nothing here reads or writes a real backup."""

import contextlib
import json
import os
import shutil
import sqlite3
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from backend import conversation_store, indexed_document_store, study_planner_store, subject_store
from planner_fixtures import PlannerDatabaseMixin
from test_colab_startup import NOTEBOOK_PATH, STATE_CELL, capture, cell, timed_namespace

MANIFEST = ".ai-tutor-snapshot.json"


def write_database(path, value, journal_mode="delete"):
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.execute(f"PRAGMA journal_mode={journal_mode}")
    connection.execute("CREATE TABLE IF NOT EXISTS state (value TEXT)")
    connection.execute("DELETE FROM state")
    connection.execute("INSERT INTO state VALUES (?)", (value,))
    connection.commit()
    connection.close()


def read_database(path):
    connection = sqlite3.connect(path)
    try:
        return connection.execute("SELECT value FROM state").fetchone()[0]
    finally:
        connection.close()


def corrupt(path):
    """Overwrite the table pages but keep the SQLite header, as a torn copy would."""
    content = bytearray(path.read_bytes())
    content[4096:] = b"\xff" * (len(content) - 4096)
    path.write_bytes(content)


def tree(root):
    return {path.relative_to(root).as_posix(): path.read_bytes() for path in root.rglob("*") if path.is_file()}


class Killed(BaseException):
    """The runtime disappears: no `except Exception` handler sees it."""


class Runtime:
    """One Colab runtime: its own local disk, sharing the Drive folder with the others."""

    def __init__(self, root, drive, **config):
        self.root = Path(tempfile.mkdtemp(dir=root))
        self.project = self.root / "AI_Tutor2"
        self.project.mkdir()
        self.namespace = timed_namespace(ENABLE_DRIVE_BACKUP=True, DRIVE_BACKUP_DIR=str(drive),
                                         PROJECT_ROOT=str(self.project), **{"RESTORE_SNAPSHOT": "auto", **config})

    def start(self):
        """Run the state cell and wait for the restore; returns what was printed."""
        with capture() as out:
            exec(compile(cell(STATE_CELL).replace("/kaggle/working", self.root.as_posix()), "state-cell", "exec"),
                 self.namespace)
            self.namespace["SNAPSHOT_RETRY_SECONDS"] = 0
            self.namespace["wait_for_state_restore"]()
        return out.getvalue()

    def save(self):
        with capture() as out:
            saved = self.namespace["save_state_snapshot"]("test")
        return saved, out.getvalue()

    def write(self, value):
        write_database(self.project / "data" / "conversations.db", value)
        write_database(self.project / "vectorstore" / "chroma.sqlite3", value)
        (self.project / "vectorstore" / "segment").mkdir(exist_ok=True)
        (self.project / "vectorstore" / "segment" / "index.bin").write_text(value)
        document = self.project / "data" / "users" / "u1" / "lecture.pdf"
        document.parent.mkdir(parents=True, exist_ok=True)
        document.write_text(value)

    def values(self):
        return {read_database(self.project / "data" / "conversations.db"),
                (self.project / "data" / "users" / "u1" / "lecture.pdf").read_text(),
                read_database(self.project / "vectorstore" / "chroma.sqlite3"),
                (self.project / "vectorstore" / "segment" / "index.bin").read_text()}


@unittest.skipUnless(NOTEBOOK_PATH.exists(), "Colab notebook not present")
class PersistenceTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.drive = self.tmp / "drive" / "backup"
        google, colab = types.ModuleType("google"), types.ModuleType("google.colab")
        colab.drive = types.SimpleNamespace(mount=lambda path: None)
        google.colab = colab
        for patcher in (patch.dict(sys.modules, {"google": google, "google.colab": colab}), patch.dict(os.environ, {})):
            patcher.start()
            self.addCleanup(patcher.stop)

    def runtime(self, **config):
        return Runtime(self.tmp, self.drive, **config)

    def saved_runtime(self, *values):
        """A runtime that saved each value in turn."""
        runtime = self.runtime()
        runtime.start()
        for value in values:
            runtime.write(value)
            saved, out = runtime.save()
            self.assertTrue(saved, out)
        return runtime

    def legacy_backup(self, value):
        """The layout older notebook versions wrote: plain folders without a manifest."""
        source = self.runtime()
        source.write(value)
        for name in ("data", "vectorstore"):
            shutil.copytree(source.project / name, self.drive / name)
        self.age(self.drive)

    def age(self, folder):
        for path in folder.rglob("*"):
            if path.is_file():
                os.utime(path, (time.time() - 3600,) * 2)

    def assert_restores(self, value, **config):
        runtime = self.runtime(**config)
        out = runtime.start()
        self.assertEqual(runtime.values(), {value})
        self.assertEqual(list(runtime.project.rglob("*-journal")) + list(runtime.project.rglob(MANIFEST)), [])
        return out


class SaveTests(PersistenceTestCase):
    def test_a_save_is_restored_by_the_next_runtime_in_the_existing_layout(self):
        self.saved_runtime("one")
        self.assertTrue((self.drive / "data" / "conversations.db").is_file())
        self.assertTrue((self.drive / "vectorstore" / "chroma.sqlite3").is_file())
        self.assertIn("Using the verified snapshot", self.assert_restores("one"))

    def test_the_snapshot_before_the_current_one_is_kept(self):
        self.saved_runtime("one", "two", "three")
        self.assertEqual(sorted(path.name for path in self.drive.iterdir()),
                         ["data", "data.previous", "vectorstore", "vectorstore.previous"])
        self.assertEqual(read_database(self.drive / "data.previous" / "conversations.db"), "two")
        self.assertEqual(read_database(self.drive / "vectorstore.previous" / "chroma.sqlite3"), "two")
        self.assert_restores("three")

    def test_both_databases_are_consistent_while_a_transaction_is_open(self):
        for journal_mode in ("delete", "wal"):
            with self.subTest(journal_mode=journal_mode):
                runtime = self.runtime()
                runtime.start()
                runtime.write("committed")
                writers = []
                for path in ("data/conversations.db", "vectorstore/chroma.sqlite3"):
                    write_database(runtime.project / path, "committed", journal_mode)
                    writer = sqlite3.connect(runtime.project / path)
                    writer.execute("UPDATE state SET value = 'uncommitted'")
                    writers.append(writer)
                saved, out = runtime.save()
                for writer in writers:
                    writer.rollback()
                    writer.close()
                self.assertTrue(saved, out)
                self.assertEqual([p.name for p in self.drive.rglob("*") if p.name.endswith(("-journal", "-wal", "-shm"))], [])
                self.assert_restores("committed")
                shutil.rmtree(self.drive)

    def test_a_large_write_that_commits_during_the_save_is_saved_whole(self):
        """A write that spilled to disk leaves a hot journal and locks the file: the save waits for it."""
        runtime = self.runtime()
        runtime.start()
        runtime.write("old")
        path = runtime.project / "data" / "conversations.db"
        writer = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        writer.execute("PRAGMA cache_size=5")
        writer.execute("BEGIN IMMEDIATE")
        writer.execute("UPDATE state SET value = 'new'")
        writer.executemany("INSERT INTO state VALUES (?)", [("x" * 3000,)] * 200)
        self.assertGreater(path.with_name("conversations.db-journal").stat().st_size, 512)
        commit = threading.Timer(0.5, lambda: writer.execute("COMMIT"))
        commit.start()
        saved, out = runtime.save()
        commit.join()
        writer.close()
        self.assertTrue(saved, out)
        connection = sqlite3.connect(self.drive / "data" / "conversations.db")
        self.assertEqual(connection.execute("SELECT COUNT(*), MIN(value) FROM state").fetchone(), (201, "new"))
        connection.close()
        self.assertFalse((self.drive / "data" / "conversations.db-journal").exists())

    def test_wal_content_that_is_not_checkpointed_yet_is_saved(self):
        runtime = self.runtime()
        runtime.start()
        runtime.write("old")
        path = runtime.project / "vectorstore" / "chroma.sqlite3"
        write_database(path, "old", "wal")
        writer = sqlite3.connect(path)
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("UPDATE state SET value = 'only in the wal'")
        writer.commit()
        saved, out = runtime.save()
        writer.close()
        self.assertTrue(saved, out)
        self.assertEqual(read_database(self.drive / "vectorstore" / "chroma.sqlite3"), "only in the wal")

    def test_a_corrupt_live_database_never_replaces_the_drive_copy(self):
        for path in ("data/conversations.db", "vectorstore/chroma.sqlite3"):
            with self.subTest(path=path):
                runtime = self.saved_runtime("good")
                before = tree(self.drive)
                corrupt(runtime.project / path)
                saved, out = runtime.save()
                self.assertFalse(saved)
                self.assertIn("BACKUP FAILED", out)
                self.assertEqual(tree(self.drive), before)
                shutil.rmtree(self.drive)

    def test_missing_live_data_never_replaces_the_drive_copy(self):
        runtime = self.saved_runtime("good")
        before = tree(self.drive)
        shutil.rmtree(runtime.project / "data")
        saved, out = runtime.save()
        self.assertFalse(saved)
        self.assertIn("data/ holds no database", out)
        self.assertEqual(tree(self.drive), before)

    def test_a_write_to_drive_that_does_not_read_back_is_not_switched_in(self):
        runtime = self.saved_runtime("good")
        runtime.write("new")
        real_copytree = shutil.copytree

        def bad_copytree(source, destination, *args, **kwargs):
            result = real_copytree(source, destination, *args, **kwargs)
            if Path(destination).name == "vectorstore.incoming":
                (Path(destination) / "segment" / "index.bin").write_text("damaged")
            return result

        with patch("shutil.copytree", side_effect=bad_copytree):
            saved, out = runtime.save()
        self.assertFalse(saved)
        self.assertIn("differs from the local copy", out)
        self.assert_restores("good")
        self.assertTrue(runtime.save()[0])      # the next save cleans up and succeeds
        self.assert_restores("new")

    def test_a_save_waits_for_index_writes_and_gives_up_without_touching_drive(self):
        runtime = self.saved_runtime("good")
        before = tree(self.drive)
        marks = runtime.namespace["_write_marks"]
        calls = []

        def changing(limit):
            calls.clear()

            def fake():
                calls.append(1)
                return len(calls) if len(calls) <= limit else marks()
            return fake

        runtime.namespace["_write_marks"] = changing(100)
        saved, out = runtime.save()
        self.assertFalse(saved)
        self.assertIn("still being uploaded or indexed", out)
        self.assertEqual(tree(self.drive), before)
        runtime.namespace["_write_marks"] = changing(2)
        self.assertTrue(runtime.save()[0])

    def test_a_runtime_that_started_empty_does_not_replace_a_backup_that_appears_later(self):
        runtime = self.runtime()
        self.assertIn("starting with empty data", runtime.start())
        self.saved_runtime("real data")
        runtime.write("empty app")
        saved, out = runtime.save()
        self.assertFalse(saved)
        self.assertIn("restart the runtime to restore it", out)
        self.assert_restores("real data")

    def test_the_preserved_evaluation_copy_is_refused(self):
        self.drive = self.tmp / "drive" / "TutorFlow_Preserved_20261230" / "AI_Tutor_Colab_Backup_Test_v3"
        with self.assertRaisesRegex(RuntimeError, "must never be written"):
            self.runtime().start()
        self.assertFalse(self.drive.exists())


class RestoreTests(PersistenceTestCase):
    def test_a_backup_of_an_older_notebook_restores_without_changing_drive(self):
        self.legacy_backup("legacy")
        before = tree(self.drive)
        self.assertIn("older notebook version", self.assert_restores("legacy"))
        self.assertEqual(tree(self.drive), before)

    def test_the_first_new_save_keeps_the_older_backup_as_the_previous_one(self):
        self.legacy_backup("legacy")
        legacy = tree(self.drive / "data")
        runtime = self.runtime()
        runtime.start()
        runtime.write("new")
        self.assertTrue(runtime.save()[0])
        self.assertEqual(tree(self.drive / "data.previous"), legacy)
        self.assert_restores("new")
        for name in ("data", "vectorstore"):
            corrupt(self.drive / name / ("conversations.db" if name == "data" else "chroma.sqlite3"))
        self.assert_restores("legacy")

    def test_a_corrupt_older_backup_stops_the_start_and_blocks_saving(self):
        self.legacy_backup("legacy")
        corrupt(self.drive / "vectorstore" / "chroma.sqlite3")
        before = tree(self.drive)
        runtime = self.runtime()
        with self.assertRaisesRegex(RuntimeError, "chroma.sqlite3"):
            runtime.start()
        self.assertEqual(list(runtime.project.iterdir()), [])
        self.assertFalse(runtime.save()[0])
        self.assertEqual(tree(self.drive), before)

    def test_an_older_backup_without_its_data_folder_is_refused(self):
        self.legacy_backup("legacy")
        shutil.rmtree(self.drive / "data")
        runtime = self.runtime()
        with self.assertRaisesRegex(RuntimeError, "there is no data/ folder"):
            runtime.start()
        self.assertEqual(list(runtime.project.iterdir()), [])
        self.assertFalse(runtime.save()[0])

    def test_a_corrupt_current_snapshot_falls_back_to_the_previous_one(self):
        for path in ("data/conversations.db", "vectorstore/chroma.sqlite3"):
            with self.subTest(path=path):
                self.saved_runtime("one", "two")
                corrupt(self.drive / path)
                self.assertIn("WARNING", self.assert_restores("one"))
                shutil.rmtree(self.drive)

    def test_a_damaged_document_is_detected_and_the_choice_is_left_to_the_user(self):
        self.saved_runtime("one", "two")
        (self.drive / "data" / "users" / "u1" / "lecture.pdf").write_text("cut")
        with self.assertRaisesRegex(RuntimeError, "does not match its checksums"):
            self.runtime().start()
        self.assert_restores("one", RESTORE_SNAPSHOT="previous")
        chosen = self.runtime(RESTORE_SNAPSHOT="current")
        chosen.start()
        self.assertEqual(chosen.values(), {"two", "cut"})

    def test_a_newer_backup_of_an_older_notebook_is_never_silently_skipped(self):
        """The old notebook replaced data/ and vectorstore/ after a verified snapshot was kept as .previous."""
        self.saved_runtime("one", "two")
        for name in ("data", "vectorstore"):
            shutil.rmtree(self.drive / name)
        self.legacy_backup("later, old notebook")
        with self.assertRaisesRegex(RuntimeError, "older version of this notebook"):
            self.runtime().start()
        self.assert_restores("later, old notebook", RESTORE_SNAPSHOT="current")

    def test_a_stale_journal_next_to_an_older_backup_is_not_replayed(self):
        """conversations.db came from SQLite's backup, but the live -journal was copied next to it."""
        self.legacy_backup("saved")
        live = self.tmp / "live.db"
        write_database(live, "older")
        writer = sqlite3.connect(live)
        writer.execute("PRAGMA cache_size=1")
        writer.execute("PRAGMA cache_spill=1")
        writer.execute("BEGIN IMMEDIATE")
        writer.execute("UPDATE state SET value = 'uncommitted'")
        writer.executemany("INSERT INTO state VALUES (?)", [("x" * 3000,)] * 200)
        journal = live.with_name("live.db-journal").read_bytes()
        writer.rollback()
        writer.close()
        self.assertGreater(len(journal), 512)
        (self.drive / "data" / "conversations.db-journal").write_bytes(journal)
        before = tree(self.drive)
        self.assertIn("leftover journal ignored", self.assert_restores("saved"))
        self.assertEqual(tree(self.drive), before)

    def test_a_wal_that_belongs_to_an_older_chroma_copy_is_applied(self):
        self.legacy_backup("saved")
        live = self.tmp / "chroma.sqlite3"
        write_database(live, "before the wal", "wal")
        writer = sqlite3.connect(live)
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("UPDATE state SET value = 'saved'")
        writer.commit()
        for suffix in ("", "-wal", "-shm"):
            shutil.copyfile(f"{live}{suffix}", self.drive / "vectorstore" / f"chroma.sqlite3{suffix}")
        writer.close()
        self.assertIn("leftover journal applied", self.assert_restores("saved"))

    def test_an_old_interrupted_swap_restores_its_complete_updating_folder(self):
        self.legacy_backup("saved")
        (self.drive / "data").rename(self.drive / "data.updating")
        self.assert_restores("saved")

    def test_local_files_are_kept(self):
        self.saved_runtime("on drive")
        runtime = self.runtime()
        runtime.write("newer local")
        self.assertIn("Kept existing runtime files", runtime.start())
        self.assertEqual(runtime.values(), {"newer local"})


class InterruptedSaveTests(PersistenceTestCase):
    def kill_during_save(self, runtime, step):
        """Run a save, but let the runtime disappear at the given Drive operation. True if it was reached."""
        drive = str(self.drive)
        count = [0]

        def wrap(real, everything=False):
            def operation(target, *args, **kwargs):
                if everything or str(target).startswith(drive) or "dir_fd" in kwargs and kwargs["dir_fd"] is not None:
                    count[0] += 1
                    if count[0] >= step:
                        raise Killed()
                return real(target, *args, **kwargs)
            return operation

        with patch("os.rename", wrap(os.rename)), patch("os.unlink", wrap(os.unlink)), \
                patch("os.rmdir", wrap(os.rmdir)), patch("os.mkdir", wrap(os.mkdir)), \
                patch("os.fsync", wrap(os.fsync, everything=True)):
            try:
                saved, out = runtime.save()
            except Killed:
                return True
        self.assertTrue(saved, out)
        return False

    def check_every_step(self, prepare, old):
        reached, outcomes = 0, set()
        for step in range(1, 200):
            shutil.rmtree(self.drive, ignore_errors=True)
            runtime = prepare()
            runtime.write("new")
            killed = self.kill_during_save(runtime, step)
            with self.subTest(step=step):
                after = self.runtime()
                after.start()
                values = after.values()
                self.assertEqual(len(values), 1, "data and vectorstore come from different snapshots")
                self.assertLessEqual(values, {old, "new"})
                outcomes |= values
                # The next runtime can save again, and leaves no unfinished folder behind.
                after.write("next")
                saved, out = after.save()
                self.assertTrue(saved, out)
                self.assertEqual([p.name for p in self.drive.iterdir() if p.name.endswith((".incoming", ".updating"))], [])
                self.assert_restores("next")
            if not killed:
                break
            reached += 1
        else:
            self.fail("the save never completed")
        self.assertGreater(reached, 8)
        self.assertEqual(outcomes, {old, "new"})

    def test_a_kill_at_any_drive_operation_leaves_a_complete_snapshot(self):
        self.check_every_step(lambda: self.saved_runtime("older", "old"), "old")

    def test_a_kill_during_the_first_save_over_an_older_backup_leaves_a_complete_snapshot(self):
        def prepare():
            self.legacy_backup("legacy")
            runtime = self.runtime()
            runtime.start()
            return runtime
        self.check_every_step(prepare, "legacy")

    def test_an_incomplete_manifest_is_not_a_snapshot(self):
        self.saved_runtime("good")
        for name in ("data", "vectorstore"):
            shutil.copytree(self.drive / name, self.drive / f"{name}.incoming")
            manifest = self.drive / f"{name}.incoming" / MANIFEST
            manifest.write_text(manifest.read_text()[:40])
        self.assert_restores("good")

    def test_manifests_list_every_saved_file(self):
        self.saved_runtime("one")
        manifests = [json.loads((self.drive / name / MANIFEST).read_text()) for name in ("data", "vectorstore")]
        self.assertEqual(manifests[0]["snapshot_id"], manifests[1]["snapshot_id"])
        self.assertEqual(set(manifests[0]["files"]), {"conversations.db", "users/u1/lecture.pdf"})
        self.assertEqual(set(manifests[1]["files"]), {"chroma.sqlite3", "segment/index.bin"})


class LegacySnapshotMigrationTests(PlannerDatabaseMixin, PersistenceTestCase):
    """A Drive backup saved before Subject Management restores and migrates with every row intact."""

    def setUp(self):
        super().setUp()
        self.start_planner_database()
        self.database = Path(study_planner_store.DATABASE_PATH)
        conversation_patch = patch.object(conversation_store, "DATABASE_PATH", self.database)
        conversation_patch.start()
        self.addCleanup(conversation_patch.stop)
        self.alice, self.bob = self.user("Alice"), self.user("Bob")
        for owner in (self.alice, self.bob):
            self.add_document(owner, "lecture.pdf", "Lecture")
            self.add_summary(owner, "lecture.pdf")
            self.add_flashcards(owner, "lecture.pdf", 3)
            self.add_quiz(owner, "lecture.pdf", f"quiz-{owner[:6]}")
            self.add_attempt(owner, "lecture.pdf", f"quiz-{owner[:6]}", score=7, answered=10, completed=True)
            conversation_store.create_conversation(owner, "Chat", ["lecture.pdf"])
            plan = study_planner_store.create_plan(owner, "Exams")
            study_planner_store.add_material(owner, plan["plan_id"], "lecture.pdf", deadline="2026-10-20")
            study_planner_store.create_session(owner, plan["plan_id"], {
                "document_id": "lecture.pdf", "activity_type": "summary", "scheduled_start": "2026-10-01T18:00:00",
                "scheduled_end": "2026-10-01T18:45:00", "duration_minutes": 45, "reason": "new_material"})
        subject_store.list_subjects(self.alice)   # make sure the current schema exists, then roll it back
        connection = sqlite3.connect(self.database)
        connection.executescript("""
            DROP INDEX IF EXISTS idx_indexed_documents_subject;
            ALTER TABLE indexed_documents DROP COLUMN subject_id;
            DROP TABLE subjects;
        """)
        connection.close()

    def table_rows(self, path: Path) -> dict:
        connection = sqlite3.connect(path)
        connection.row_factory = sqlite3.Row
        try:
            tables = [row[0] for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT IN ('subjects', 'sqlite_sequence')")]
            return {table: sorted(tuple((key, row[key]) for key in row.keys() if key != "subject_id")
                                  for row in connection.execute(f"SELECT * FROM {table}")) for table in tables}
        finally:
            connection.close()

    def test_pre_subject_snapshot_restores_and_migrates_every_row_intact(self):
        before = self.table_rows(self.database)
        for table in ("users", "indexed_documents", "conversations", "document_summaries", "flashcard_sets",
                      "quizzes", "quiz_attempts", "study_plans", "study_plan_materials", "study_sessions"):
            self.assertTrue(before.get(table), table)   # every feature really has data
        live = self.runtime()
        live.start()
        live.write("x")                                 # a vectorstore and an uploaded file
        shutil.copy(self.database, live.project / "data" / "conversations.db")
        saved, out = live.save()
        self.assertTrue(saved, out)
        after = self.runtime()
        after.start()
        restored = after.project / "data" / "conversations.db"
        modules = [module for module in sys.modules.values()
                   if getattr(module, "__name__", "").startswith("backend.") and hasattr(module, "DATABASE_PATH")]
        with contextlib.ExitStack() as stack:
            for module in modules:
                stack.enter_context(patch.object(module, "DATABASE_PATH", restored))
            self.assertEqual(subject_store.list_subjects(self.alice), [])   # runs the Subject migration
            documents = indexed_document_store.list_indexed_documents(self.alice)
            self.assertEqual([(d["document_id"], d["subject_id"]) for d in documents], [("lecture.pdf", None)])
            self.assertEqual(len(conversation_store.list_conversations(self.bob)), 1)
            self.assertEqual(len(study_planner_store.list_sessions(self.bob)), 1)
        self.assertEqual(self.table_rows(restored), before)   # no existing row changed, nothing lost
        connection = sqlite3.connect(restored)
        columns = {row[1] for row in connection.execute("PRAGMA table_info(indexed_documents)")}
        connection.close()
        self.assertIn("subject_id", columns)


if __name__ == "__main__":
    unittest.main()
