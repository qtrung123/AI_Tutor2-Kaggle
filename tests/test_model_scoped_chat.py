"""Model-scoped RAG chat: every conversation belongs to one user, one document and one generation model,
like Summaries, Flashcards and Quizzes. Covers the selected model really answering, switching models
(empty chat for a model without one, its own history restored when switching back), "New chat" for all
five models, no cross-model history in a prompt, the non-destructive migration of existing conversations
and the Evaluation Export. No real model is pulled, loaded or called."""

import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from langchain_core.documents import Document

from backend import auth_store, conversation_store, evaluation_export, indexed_document_store, quiz_store, rag_service
from backend.main import app
from tests.test_chat_streaming import FakeStreamingModel
from tests.test_five_model_support import ALL_REFS

FIVE_MODELS = ("qwen-2.5-7b", "gemma3-12b", "llama3.1-8b", "mistral-7b", "phi3.5-mini")


class ScopedChatTestBase(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.database = Path(self.temp.name) / "chat.db"
        self.patches = [
            patch.object(auth_store, "DATABASE_PATH", self.database),
            patch.object(conversation_store, "DATABASE_PATH", self.database),
            patch.object(quiz_store, "DATABASE_PATH", self.database),
            patch.object(indexed_document_store, "DATABASE_PATH", self.database),
            patch.object(indexed_document_store, "INDEXED_FILES_PATH", Path(self.temp.name) / "indexed.json"),
            patch.object(rag_service, "ChatOllama", FakeStreamingModel),
            patch.dict(rag_service._CHAT_MODELS, clear=True),
            patch.object(rag_service, "_retrieve_conversation_docs", side_effect=lambda owner, _query, ids: [Document(
                page_content="Paging maps virtual pages to physical frames.",
                metadata={"source": ids[0], "page": 3, "owner_id": owner, "document_id": ids[0]})]),
        ]
        for item in self.patches:
            item.start()
        FakeStreamingModel.instances, FakeStreamingModel.fail_after = [], None
        self.user = auth_store.create_user("Owner", "scoped-chat@example.com", "long-password-123")
        self.owner = self.user["id"]

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()
        self.temp.cleanup()

    def chat(self, model_id, document="unit2.pdf", new=False):
        return conversation_store.create_conversation(self.owner, "New conversation", [document], new, model_id=model_id)

    def ask(self, conversation, question, model_id, streaming=False):
        if streaming:
            return list(rag_service.stream_conversation_message(self.owner, conversation["id"], question, model_id))[-1]
        return rag_service.answer_conversation_message(self.owner, conversation["id"], question, model_id)

    def contents(self, conversation):
        return [m["content"] for m in conversation_store.get_conversation(self.owner, conversation["id"])["messages"]]

    def listed(self, model_id, document="unit2.pdf"):
        return [c["id"] for c in conversation_store.list_conversations(self.owner, model_id)
                if c["document_id"] == document]


class SelectedModelAnswersTests(ScopedChatTestBase):
    def test_each_of_the_five_models_answers_with_its_own_runtime_reference(self):
        """Not a hard-coded Qwen: the model called and the model recorded are the selected one."""
        for model_id in FIVE_MODELS:
            with self.subTest(model_id=model_id):
                result = self.ask(self.chat(model_id), f"Question for {model_id}", model_id, streaming=model_id != "qwen-2.5-7b")
                self.assertEqual(FakeStreamingModel.instances[-1].options["model"], ALL_REFS[model_id])
                self.assertEqual((result["model_id"], result["assistant_message"]["model_id"]), (model_id, model_id))
                self.assertEqual(result["assistant_message"]["runtime_model"], ALL_REFS[model_id])


class ModelSwitchingTests(ScopedChatTestBase):
    def test_switching_qwen_to_gemma_shows_an_empty_chat_and_switching_back_restores_qwen(self):
        qwen = self.chat("qwen-2.5-7b")
        for index in range(5):   # the learner's five Qwen questions
            self.ask(qwen, f"Qwen question {index}", "qwen-2.5-7b", streaming=bool(index % 2))
        self.assertEqual(self.listed("gemma3-12b"), [])          # Gemma has no chat for Unit 2 yet
        gemma = self.chat("gemma3-12b")                          # what the Study Session's first question creates
        self.assertNotEqual(gemma["id"], qwen["id"])
        self.assertEqual(gemma["messages"], [])
        self.ask(gemma, "Gemma question", "gemma3-12b")
        self.assertEqual(self.listed("gemma3-12b"), [gemma["id"]])
        # Back to Qwen: its own conversation, all ten messages, nothing of Gemma's.
        self.assertEqual(self.listed("qwen-2.5-7b"), [qwen["id"]])
        restored = self.chat("qwen-2.5-7b")
        self.assertEqual(restored["id"], qwen["id"])
        self.assertEqual(len(restored["messages"]), 10)
        self.assertNotIn("Gemma question", self.contents(qwen))
        self.assertEqual({m["model_id"] for m in restored["messages"] if m["role"] == "assistant"}, {"qwen-2.5-7b"})

    def test_new_chat_works_for_all_five_models_and_stays_in_its_model(self):
        for model_id in FIVE_MODELS:
            with self.subTest(model_id=model_id):
                first = self.chat(model_id)
                self.ask(first, "First chat", model_id)
                second = self.chat(model_id, new=True)
                self.assertNotEqual(second["id"], first["id"])
                self.assertEqual(second["model_id"], model_id)
                self.assertEqual(sorted(self.listed(model_id)), sorted([first["id"], second["id"]]))
                self.assertEqual(self.chat(model_id)["id"], first["id"])    # without the flag: the model's first chat
        every = conversation_store.list_conversations(self.owner)
        self.assertEqual(len(every), 10)
        self.assertEqual({c["model_id"] for c in every}, set(FIVE_MODELS))

    def test_chats_are_scoped_by_user_and_document_too(self):
        other = auth_store.create_user("Other", "other-scoped@example.com", "long-password-123")
        mine = self.chat("gemma3-12b")
        unit3 = self.chat("gemma3-12b", document="unit3.pdf")
        self.assertNotEqual(mine["id"], unit3["id"])
        self.assertEqual(self.listed("gemma3-12b"), [mine["id"]])
        self.assertEqual(conversation_store.list_conversations(other["id"], "gemma3-12b"), [])
        with self.assertRaises(ValueError):
            rag_service.answer_conversation_message(other["id"], mine["id"], "Q?", "gemma3-12b")


class HistoryIsolationTests(ScopedChatTestBase):
    def test_a_model_never_receives_another_models_history(self):
        qwen, gemma = self.chat("qwen-2.5-7b"), self.chat("gemma3-12b")
        self.ask(qwen, "QWEN-ONLY question about paging", "qwen-2.5-7b")
        self.ask(gemma, "Gemma first question", "gemma3-12b")
        self.ask(gemma, "And why?", "gemma3-12b", streaming=True)
        gemma_prompt = FakeStreamingModel.instances[-1].prompt
        self.assertIn("Gemma first question", gemma_prompt)           # its own history is kept
        self.assertNotIn("QWEN-ONLY", gemma_prompt)

    def test_another_model_is_refused_before_anything_is_saved_or_generated(self):
        qwen = self.chat("qwen-2.5-7b")
        self.ask(qwen, "What is paging?", "qwen-2.5-7b")
        calls = len(FakeStreamingModel.instances)
        for model_id in FIVE_MODELS[1:]:
            with self.subTest(model_id=model_id):
                with self.assertRaises(conversation_store.ConversationModelMismatch):
                    self.ask(qwen, "Hijack?", model_id)
                with self.assertRaises(conversation_store.ConversationModelMismatch):
                    rag_service.stream_conversation_message(self.owner, qwen["id"], "Hijack?", model_id)
        self.assertEqual(len(FakeStreamingModel.instances), calls)
        self.assertEqual(self.contents(qwen)[-2:], ["What is paging?", self.contents(qwen)[-1]])
        self.assertEqual(len(self.contents(qwen)), 2)

    def test_api_returns_409_for_another_models_chat_and_lists_per_model(self):
        with TestClient(app) as client, \
                patch("backend.api.conversations.list_uploaded_sources", return_value=[{"title": "unit2.pdf"}]), \
                patch("backend.api.conversations.prepare_generation_model", return_value={"ready": True}):
            client.post("/api/auth/signup", json={"display_name": "Api", "email": "api-scoped@example.com",
                                                  "password": "long-password-123"})
            qwen = client.post("/api/conversations", json={"document_ids": ["unit2.pdf"], "model_id": "qwen-2.5-7b"}).json()
            gemma = client.post("/api/conversations", json={"document_ids": ["unit2.pdf"], "model_id": "gemma3-12b"}).json()
            self.assertNotEqual(qwen["id"], gemma["id"])
            self.assertEqual((qwen["model_id"], gemma["model_id"]), ("qwen-2.5-7b", "gemma3-12b"))
            ok = client.post(f"/api/conversations/{qwen['id']}/messages", json={"message": "Hi", "model_id": "qwen-2.5-7b"})
            self.assertEqual(ok.status_code, 200)
            refused = client.post(f"/api/conversations/{qwen['id']}/messages", json={"message": "Hi", "model_id": "gemma3-12b"})
            self.assertEqual(refused.status_code, 409)
            refused_stream = client.post(f"/api/conversations/{qwen['id']}/messages", headers={"Accept": "text/event-stream"},
                                         json={"message": "Hi", "model_id": "phi3.5-mini"})
            self.assertEqual(refused_stream.status_code, 409)
            self.assertEqual([c["id"] for c in client.get("/api/conversations?model_id=gemma3-12b").json()], [gemma["id"]])
            self.assertEqual([c["id"] for c in client.get("/api/conversations?model_id=qwen-2.5-7b").json()], [qwen["id"]])
            self.assertEqual(client.get("/api/conversations?model_id=mistral-7b").json(), [])
            self.assertEqual(len(client.get("/api/conversations").json()), 2)
            self.assertEqual(client.get("/api/conversations?model_id=not-a-model").status_code, 400)
            self.assertEqual(client.post("/api/conversations", json={"document_ids": ["unit2.pdf"], "model_id": "bogus"}).status_code, 400)


class LegacyDatabaseBase(ScopedChatTestBase):
    """Conversations saved before conversations.model_id existed."""

    def legacy_database(self, conversations):
        """Build the pre-change schema, then insert `conversations`: {id: [(role, content, model_id), ...]}."""
        conversation_store.initialize_conversation_store()
        with closing(sqlite3.connect(self.database)) as connection, connection:
            connection.execute("DROP INDEX IF EXISTS idx_conversations_scope")
            connection.execute("ALTER TABLE conversations DROP COLUMN model_id")
            for number, (conversation_id, messages) in enumerate(conversations.items()):
                connection.execute(
                    "INSERT INTO conversations (id, title, created_at, updated_at, owner_id, document_id) "
                    "VALUES (?, ?, ?, ?, ?, 'unit2.pdf')",
                    (conversation_id, conversation_id, f"2026-12-0{number + 1}T00:00:00+00:00",
                     f"2026-12-0{number + 1}T00:00:00+00:00", self.owner))
                connection.execute("INSERT INTO conversation_sources VALUES (?, 'unit2.pdf')", (conversation_id,))
                for index, (role, content, model_id) in enumerate(messages):
                    message_id = f"{conversation_id}-{index}"
                    connection.execute(
                        "INSERT INTO messages (id, conversation_id, role, content, created_at, model_id) "
                        "VALUES (?, ?, ?, ?, ?, ?)",
                        (message_id, conversation_id, role, content, f"2026-12-01T00:00:{index:02d}+00:00", model_id))
                    if role == "assistant":
                        connection.execute("INSERT INTO message_citations (message_id, document_id, page, chunk, content) "
                                           "VALUES (?, 'unit2.pdf', '3', '', 'cited')", (message_id,))

    def snapshot(self):
        with closing(sqlite3.connect(self.database)) as connection:
            return (connection.execute("SELECT id, conversation_id, role, content, model_id FROM messages ORDER BY id").fetchall(),
                    connection.execute("SELECT message_id, content FROM message_citations ORDER BY id").fetchall())

    def scopes(self):
        with closing(sqlite3.connect(self.database)) as connection:
            return dict(connection.execute("SELECT id, model_id FROM conversations").fetchall())



class MigrationTests(LegacyDatabaseBase):
    def test_backfill_uses_only_reliable_metadata_and_keeps_every_message(self):
        qwen_exchanges = [item for n in range(5) for item in
                          (("user", f"Q{n}", None), ("assistant", f"A{n}", "qwen-2.5-7b"))]
        self.legacy_database({
            "qwen-chat": qwen_exchanges,
            "mixed-chat": [("user", "Q", None), ("assistant", "A", "qwen-2.5-7b"),
                           ("user", "Q2", None), ("assistant", "A2", "gemma3-12b")],
            "unknown-chat": [("user", "Q", None), ("assistant", "A", None)],
            "partly-unknown": [("user", "Q", None), ("assistant", "A", None),
                               ("user", "Q2", None), ("assistant", "A2", "qwen-2.5-7b")],
            "empty-chat": [],
            "question-only": [("user", "Unanswered", None)],
        })
        before = self.snapshot()
        conversation_store.initialize_conversation_store()
        conversation_store.initialize_conversation_store()   # idempotent
        self.assertEqual(self.scopes(), {"qwen-chat": "qwen-2.5-7b", "mixed-chat": None, "unknown-chat": None,
                                         "partly-unknown": None, "empty-chat": None, "question-only": None})
        self.assertEqual(self.snapshot(), before)            # no message or citation changed or removed
        self.assertEqual(self.listed("qwen-2.5-7b"), ["qwen-chat"])
        for model_id in FIVE_MODELS[1:]:
            self.assertEqual(self.listed(model_id), [])
        self.assertEqual(len(conversation_store.list_conversations(self.owner)), 6)   # all still stored
        # Switching back to Qwen restores its migrated history; the Study Session reuses it.
        restored = self.chat("qwen-2.5-7b")
        self.assertEqual(restored["id"], "qwen-chat")
        self.assertEqual(len(restored["messages"]), 10)

    def test_unattributed_history_is_never_continued_but_an_empty_chat_is_claimed(self):
        self.legacy_database({"mixed-chat": [("user", "Q", None), ("assistant", "A", "qwen-2.5-7b"),
                                             ("user", "Q2", None), ("assistant", "A2", "gemma3-12b")],
                              "unknown-chat": [("user", "Q", None), ("assistant", "A", None)],
                              "empty-chat": [], "question-only": [("user", "Unanswered", None)]})
        conversation_store.initialize_conversation_store()
        for conversation_id in ("mixed-chat", "unknown-chat"):
            for model_id in ("qwen-2.5-7b", "gemma3-12b"):
                with self.subTest(conversation=conversation_id, model=model_id):
                    with self.assertRaises(conversation_store.ConversationModelMismatch):
                        rag_service.answer_conversation_message(self.owner, conversation_id, "More?", model_id)
        self.assertEqual(FakeStreamingModel.instances, [])
        rag_service.answer_conversation_message(self.owner, "empty-chat", "First?", "llama3.1-8b")
        rag_service.answer_conversation_message(self.owner, "question-only", "Again?", "mistral-7b")
        self.assertEqual(self.scopes()["empty-chat"], "llama3.1-8b")
        self.assertEqual(self.scopes()["question-only"], "mistral-7b")
        self.assertEqual(self.scopes()["mixed-chat"], None)

    def test_an_attributed_conversation_is_never_re_attributed(self):
        conversation = self.chat("gemma3-12b")
        with closing(sqlite3.connect(self.database)) as connection, connection:
            connection.execute("INSERT INTO messages (id, conversation_id, role, content, created_at, model_id) "
                               "VALUES ('x', ?, 'assistant', 'odd', '2026-12-01T00:00:00+00:00', 'qwen-2.5-7b')",
                               (conversation["id"],))
        conversation_store.initialize_conversation_store()
        self.assertEqual(self.scopes()[conversation["id"]], "gemma3-12b")


class ExportTests(LegacyDatabaseBase):
    def export(self):
        with patch.object(evaluation_export.quiz_store, "_connect", lambda: conversation_store._connect()):
            return evaluation_export.build_export(self.owner, resolve_evidence=False)

    def answers(self, export):
        return {answer["message_id"]: answer for document in export["documents"] for model in document["models"]
                for answer in model["chat_answers"]}

    def test_export_keeps_every_question_answer_citation_model_and_timing(self):
        self.legacy_database({"mixed-chat": [("user", "Mixed Q", None), ("assistant", "Mixed A", "qwen-2.5-7b"),
                                             ("user", "Mixed Q2", None), ("assistant", "Mixed A2", "gemma3-12b")],
                              "unknown-chat": [("user", "Old Q", None), ("assistant", "Old A", None)]})
        conversation_store.initialize_conversation_store()
        gemma = self.chat("gemma3-12b")
        done = self.ask(gemma, "Gemma Q", "gemma3-12b", streaming=True)
        answers = self.answers(self.export())
        self.assertEqual(len(answers), 4)                    # every stored answer, attributed or not
        new = answers[done["assistant_message"]["id"]]
        self.assertEqual((new["question"], new["model_id"], new["conversation_model_id"], new["runtime_model"]),
                         ("Gemma Q", "gemma3-12b", "gemma3-12b", ALL_REFS["gemma3-12b"]))
        self.assertIsInstance(new["response_ms"], int)
        self.assertIsInstance(new["first_token_ms"], int)
        self.assertTrue(new["citations"])
        mixed = [answers["mixed-chat-1"], answers["mixed-chat-3"]]
        self.assertEqual([(a["question"], a["model_id"], a["conversation_model_id"]) for a in mixed],
                         [("Mixed Q", "qwen-2.5-7b", "unknown"), ("Mixed Q2", "gemma3-12b", "unknown")])
        old = answers["unknown-chat-1"]
        self.assertEqual((old["question"], old["answer"], old["model_id"], old["conversation_model_id"]),
                         ("Old Q", "Old A", "unknown", "unknown"))
        self.assertEqual(old["citations"], [{"document_id": "unit2.pdf", "page": "3", "content": "cited"}])
        markdown = evaluation_export.render_markdown(self.export())
        self.assertIn("(chat of `gemma3-12b`)", markdown)


if __name__ == "__main__":
    unittest.main()
