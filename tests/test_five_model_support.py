"""Five selectable generation models (Qwen 2.5 7B default, Gemma 3 12B, Llama 3.1 8B, Mistral 7B v0.3,
Phi-3.5 Mini): registry, lazy startup, sequential switching on a small GPU, RAG chat attribution and
response time, and the evaluation export of chat answers. No real model is pulled, loaded or called."""

import sqlite3
import tempfile
from contextlib import closing
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
from langchain_core.documents import Document

from backend import auth_store, conversation_store, evaluation_export, model_registry, quiz_service, rag_service
from tests.test_chat_streaming import PIECES, FakeStreamingModel
from tests.test_model_scoped_flashcards import DOC, save_model_cards
from tests.test_quiz_generation_tracking import quiz_result
from tests.test_quiz_multi_blank import QuizDbTestCase

ROOT = Path(__file__).parents[1]
QWEN_REF = "hf.co/bartowski/Qwen2.5-7B-Instruct-GGUF:Q4_K_M"
NEW_MODELS = {
    "llama3.1-8b": ("Llama 3.1 8B", "llama3.1:8b-instruct-q4_K_M"),
    "mistral-7b": ("Mistral 7B v0.3", "mistral:7b-instruct-v0.3-q4_K_M"),   # not the stale v0.2-size tag
    "phi3.5-mini": ("Phi-3.5 Mini 3.8B", "phi3.5:3.8b-mini-instruct-q4_K_M"),
}
ALL_REFS = {"qwen-2.5-7b": QWEN_REF, "gemma3-12b": "gemma3:12b-it-q4_K_M",
            **{model_id: ref for model_id, (_label, ref) in NEW_MODELS.items()}}


class RegistryTests(unittest.TestCase):
    def test_new_models_resolve_to_their_exact_ollama_references_and_back(self):
        for model_id, (label, reference) in NEW_MODELS.items():
            with self.subTest(model_id=model_id):
                self.assertEqual(model_registry.resolve_generation_model(model_id), reference)
                self.assertEqual(model_registry.generation_model_label(model_id), label)
                self.assertEqual(model_registry.describe_generation_model(reference)["model_id"], model_id)
                self.assertEqual(model_registry.view_model_id(model_id), model_id)

    def test_qwen_stays_the_default(self):
        self.assertEqual(model_registry.resolve_generation_model(None), QWEN_REF)
        with patch.object(model_registry, "_is_installed", return_value=False):
            offered = model_registry.list_generation_models()
        self.assertEqual([item["id"] for item in offered if item["default"]], ["qwen-2.5-7b"])

    def test_every_model_saves_quizzes_under_a_distinct_identity(self):
        """Quiz reuse compares (name, quantization) of the generating model: no two models may share it,
        or one model's saved quiz could be served for another."""
        identities = {model_id: tuple(model_registry.describe_generation_model(ref)[key] for key in ("name", "quantization"))
                      for model_id, ref in ALL_REFS.items()}
        self.assertEqual(len(set(identities.values())), 5, identities)
        llama_quiz = {"generation_model": model_registry.describe_generation_model(ALL_REFS["llama3.1-8b"])}
        self.assertTrue(quiz_service._saved_quiz_uses_model(llama_quiz, ALL_REFS["llama3.1-8b"]))
        for other in ("qwen-2.5-7b", "gemma3-12b", "mistral-7b", "phi3.5-mini"):
            self.assertFalse(quiz_service._saved_quiz_uses_model(llama_quiz, ALL_REFS[other]))

    def test_quiz_flashcards_come_only_from_the_quiz_model(self):
        """Without an explicit flashcard model, a new model's quiz reads only its own flashcards."""
        for model_id in NEW_MODELS:
            with self.subTest(model_id=model_id), \
                 patch.object(quiz_service, "usable_flashcards", return_value=["card"]) as usable:
                quiz_service.quiz_flashcards("owner", "doc.pdf", ALL_REFS[model_id], None)
                usable.assert_called_once_with("owner", "doc.pdf", model_id)

    def test_startup_offers_all_five_but_pulls_and_warms_only_qwen(self):
        startup = (ROOT / "deployment" / "start_kaggle.sh").read_text(encoding="utf-8")
        self.assertIn("for required_model_id in qwen-2.5-7b gemma3-12b llama3.1-8b mistral-7b phi3.5-mini; do", startup)
        unconditional = startup[startup.index('log "Starting Ollama"'):startup.index('if [[ "$PRELOAD_ALL_MODELS"')]
        warmup = startup[startup.index("start_model_warmup() {"):startup.index("assert_health_models() {")]
        for variable in ("OLLAMA_LLAMA31_8B_MODEL", "OLLAMA_MISTRAL_7B_MODEL", "OLLAMA_PHI35_MINI_MODEL"):
            with self.subTest(variable=variable):
                self.assertIn(f'{variable}="${{{variable}:-', startup)
                self.assertNotIn(f'pull_model "${variable}"', unconditional)
                self.assertNotIn(variable, warmup)
        self.assertIn('export AI_TUTOR_EXCLUSIVE_GENERATION_MODEL="${AI_TUTOR_EXCLUSIVE_GENERATION_MODEL:-true}"', startup)


def fake_ollama(loaded: list[str], fail: bool = False):
    """httpx.Client stand-in: GET /api/ps lists `loaded`; POST records the unload requests."""
    client = MagicMock()
    if fail:
        client.get.side_effect = httpx.ConnectError("ollama down")
    else:
        client.get.return_value.json.return_value = {"models": [{"name": name} for name in loaded]}
    client_type = MagicMock()
    client_type.return_value.__enter__.return_value = client
    return client_type, client


class SequentialSwitchingTests(unittest.TestCase):
    """GENERATION_MODEL_EXCLUSIVE: one generation model resident at a time on a 15 GB T4."""

    def release(self, target: str, loaded: list[str], *, exclusive=True, backend="ollama", fail=False):
        client_type, client = fake_ollama(loaded, fail)
        with patch.object(model_registry, "GENERATION_MODEL_EXCLUSIVE", exclusive), \
             patch.object(model_registry, "LLM_BACKEND", backend), \
             patch.object(model_registry.httpx, "Client", client_type):
            released = model_registry.release_other_generation_models(target)
        unloads = [call.kwargs["json"] for call in client.post.call_args_list]
        return released, unloads, client_type

    def test_switching_unloads_the_previous_generation_model_but_never_embeddings_or_vision(self):
        released, unloads, _ = self.release(ALL_REFS["llama3.1-8b"], [QWEN_REF, "bge-m3:latest", "qwen2.5vl:3b"])
        self.assertEqual(released, [QWEN_REF])
        self.assertEqual(unloads, [{"model": QWEN_REF, "keep_alive": 0, "stream": False}])

    def test_several_resident_generation_models_are_all_released(self):
        released, _, _ = self.release(ALL_REFS["phi3.5-mini"], [ALL_REFS["gemma3-12b"], ALL_REFS["mistral-7b"], "bge-m3:latest"])
        self.assertEqual(released, [ALL_REFS["gemma3-12b"], ALL_REFS["mistral-7b"]])

    def test_a_model_already_loaded_is_never_reloaded_and_nothing_is_unloaded(self):
        released, unloads, _ = self.release(QWEN_REF, [QWEN_REF, ALL_REFS["gemma3-12b"], "bge-m3:latest"])
        self.assertEqual((released, unloads), ([], []))

    def test_off_by_default_and_on_vllm_no_request_is_made(self):
        for kwargs in ({"exclusive": False}, {"backend": "vllm"}):
            with self.subTest(**kwargs):
                released, _, client_type = self.release(ALL_REFS["llama3.1-8b"], [QWEN_REF], **kwargs)
                self.assertEqual(released, [])
                client_type.assert_not_called()

    def test_an_ollama_error_never_fails_the_request(self):
        released, unloads, _ = self.release(ALL_REFS["mistral-7b"], [], fail=True)
        self.assertEqual((released, unloads), ([], []))

    def test_prepare_releases_before_generation_and_reports_it(self):
        with patch.object(model_registry, "_is_installed", return_value=True), \
             patch.object(model_registry, "release_other_generation_models", return_value=[QWEN_REF]) as release:
            result = model_registry.prepare_generation_model("llama3.1-8b")
        release.assert_called_once_with(ALL_REFS["llama3.1-8b"])
        self.assertEqual((result["ready"], result["released_models"]), (True, 1))


class ChatTestBase(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.database = Path(self.temp.name) / "chat.db"
        self.patches = [
            patch.object(auth_store, "DATABASE_PATH", self.database),
            patch.object(conversation_store, "DATABASE_PATH", self.database),
            patch.object(rag_service, "ChatOllama", FakeStreamingModel),
            patch.dict(rag_service._CHAT_MODELS, clear=True),
            patch.object(rag_service, "_retrieve_conversation_docs", side_effect=lambda owner, *_: [Document(
                page_content="Paging maps virtual pages to physical frames.",
                metadata={"source": "lecture.pdf", "page": 3, "owner_id": owner, "document_id": "lecture.pdf"})]),
        ]
        for item in self.patches:
            item.start()
        FakeStreamingModel.instances, FakeStreamingModel.fail_after = [], None
        self.user = auth_store.create_user("Owner", "five-models@example.com", "long-password-123")
        self.conversation = conversation_store.create_conversation(self.user["id"], "New conversation", ["lecture.pdf"])

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()
        self.temp.cleanup()

    def assistant_rows(self):
        return [m for m in conversation_store.get_conversation(self.user["id"], self.conversation["id"])["messages"]
                if m["role"] == "assistant"]


class ChatAttributionTests(ChatTestBase):
    """The RAG chatbot answers with the selected model, and each saved answer names that model."""

    def chat_for(self, model_id):
        return conversation_store.create_conversation(self.user["id"], "New conversation", ["lecture.pdf"],
                                                      model_id=model_id)

    def test_switching_models_uses_each_models_own_chat_and_records_the_model_that_answered(self):
        """Qwen answers in its chat, the learner switches to Llama (streamed), then Phi (JSON): each model
        answers in its own conversation, the model called is the one selected, every saved answer names it,
        and no prompt carries another model's exchange. (Before model-scoped chats one conversation was
        continued across models and the second model saw the first model's history.)"""
        qwen, llama, phi = self.conversation, self.chat_for("llama3.1-8b"), self.chat_for("phi3.5-mini")
        rag_service.answer_conversation_message(self.user["id"], qwen["id"], "What is paging?", "qwen-2.5-7b")
        events = list(rag_service.stream_conversation_message(self.user["id"], llama["id"], "And the TLB?",
                                                              "llama3.1-8b"))
        rag_service.answer_conversation_message(self.user["id"], phi["id"], "Why?", "phi3.5-mini")
        self.assertEqual([instance.options["model"] for instance in FakeStreamingModel.instances],
                         [QWEN_REF, ALL_REFS["llama3.1-8b"], ALL_REFS["phi3.5-mini"]])
        self.assertEqual((events[0]["model_id"], events[-1]["model_id"]), ("llama3.1-8b", "llama3.1-8b"))
        self.assertEqual(events[-1]["assistant_message"]["model_id"], "llama3.1-8b")
        rows = [message for conversation in (qwen, llama, phi)
                for message in conversation_store.get_conversation(self.user["id"], conversation["id"])["messages"]
                if message["role"] == "assistant"]
        self.assertEqual([(row["model_id"], row["runtime_model"]) for row in rows],
                         [("qwen-2.5-7b", QWEN_REF), ("llama3.1-8b", ALL_REFS["llama3.1-8b"]),
                          ("phi3.5-mini", ALL_REFS["phi3.5-mini"])])
        for row in rows:
            self.assertIsInstance(row["response_ms"], int)
        self.assertIsInstance(rows[1]["first_token_ms"], int)      # streamed
        self.assertIsNone(rows[0]["first_token_ms"])                # JSON answer: nothing streamed
        self.assertTrue(all(row["citations"] and row["grounding_status"] == "supported" for row in rows))
        # History isolation: Llama and Phi never see Qwen's exchange.
        self.assertNotIn("What is paging?", FakeStreamingModel.instances[1].prompt)
        self.assertNotIn("And the TLB?", FakeStreamingModel.instances[2].prompt)
        self.assertEqual(conversation_store.get_conversation(self.user["id"], qwen["id"])["model_id"], "qwen-2.5-7b")

    def test_another_model_can_never_continue_a_chat(self):
        rag_service.answer_conversation_message(self.user["id"], self.conversation["id"], "What is paging?", "qwen-2.5-7b")
        for model_id in ("gemma3-12b", "llama3.1-8b", "mistral-7b", "phi3.5-mini"):
            with self.subTest(model_id=model_id):
                with self.assertRaises(conversation_store.ConversationModelMismatch):
                    rag_service.answer_conversation_message(self.user["id"], self.conversation["id"], "Q?", model_id)
                with self.assertRaises(conversation_store.ConversationModelMismatch):
                    rag_service.stream_conversation_message(self.user["id"], self.conversation["id"], "Q?", model_id)
        self.assertEqual(len(FakeStreamingModel.instances), 1)   # only Qwen was ever called
        self.assertEqual(len(conversation_store.get_conversation(self.user["id"], self.conversation["id"])["messages"]), 2)

    def test_a_fixed_answer_without_a_model_call_records_no_runtime_model(self):
        with patch.object(rag_service, "_retrieve_conversation_docs", return_value=[]):
            result = rag_service.answer_conversation_message(self.user["id"], self.conversation["id"], "Unrelated?",
                                                             "mistral-7b")
        self.assertEqual(result["answer"], rag_service.NO_CONTEXT_ANSWER)
        [row] = self.assistant_rows()
        self.assertEqual((row["model_id"], row["runtime_model"]), ("mistral-7b", None))
        self.assertEqual(FakeStreamingModel.instances, [])

    def test_existing_messages_are_kept_and_the_new_columns_are_added_empty(self):
        with closing(sqlite3.connect(self.database)) as connection, connection:
            connection.execute("ALTER TABLE messages DROP COLUMN model_id")   # an older database
            connection.execute("INSERT INTO messages (id, conversation_id, role, content, created_at) VALUES "
                               "('old', ?, 'assistant', 'Old answer', '2025-01-01T00:00:00+00:00')",
                               (self.conversation["id"],))
        conversation_store.initialize_conversation_store()
        [row] = self.assistant_rows()
        self.assertEqual((row["id"], row["content"], row["model_id"], row["response_ms"]), ("old", "Old answer", None, None))


class ChatExportTests(ChatTestBase):
    def test_export_groups_chat_answers_by_the_model_that_answered_with_response_time(self):
        rag_service.answer_conversation_message(self.user["id"], self.conversation["id"], "What is paging?", "gemma3-12b")
        mistral = conversation_store.create_conversation(self.user["id"], "New conversation", ["lecture.pdf"],
                                                         model_id="mistral-7b")
        list(rag_service.stream_conversation_message(self.user["id"], mistral["id"], "And the TLB?", "mistral-7b"))
        with patch.object(evaluation_export.quiz_store, "_connect", lambda: conversation_store._connect()):
            export = evaluation_export.build_export(self.user["id"], resolve_evidence=False)
            only_mistral = evaluation_export.build_export(self.user["id"], model_ids=["mistral-7b"], resolve_evidence=False)
        [document] = export["documents"]
        by_model = {model["model_id"]: model for model in document["models"]}
        self.assertEqual(set(by_model), {"gemma3-12b", "mistral-7b"})
        [answer] = by_model["mistral-7b"]["chat_answers"]
        self.assertEqual((answer["question"], answer["runtime_model"], answer["llm_generated"]),
                         ("And the TLB?", ALL_REFS["mistral-7b"], True))
        self.assertEqual(answer["answer"], "".join(PIECES))
        self.assertEqual(answer["conversation_model_id"], "mistral-7b")
        self.assertEqual(by_model["gemma3-12b"]["chat_answers"][0]["conversation_model_id"], "gemma3-12b")
        self.assertIsInstance(answer["response_ms"], int)
        self.assertEqual(by_model["mistral-7b"]["counts"]["chat_answers"], 1)
        self.assertEqual(by_model["gemma3-12b"]["chat_response_ms"]["answers_timed"], 1)
        self.assertEqual([m["model_id"] for m in only_mistral["documents"][0]["models"]], ["mistral-7b"])
        markdown = evaluation_export.render_markdown(export)
        self.assertIn("#### Chat answer", markdown)
        self.assertIn("**Question:** And the TLB?", markdown)
        self.assertIn("- Response time: ", markdown)

    def test_fallback_answers_are_labelled_and_kept_out_of_model_latency(self):
        """A fixed "I don't know" answer (no retrieved context, no model call) is answer_source "fallback",
        counted apart and never averaged into the model's response time; an LLM answer is "llm"."""
        rag_service.answer_conversation_message(self.user["id"], self.conversation["id"], "What is paging?", "phi3.5-mini")
        with patch.object(rag_service, "_retrieve_conversation_docs", return_value=[]):
            list(rag_service.stream_conversation_message(self.user["id"], self.conversation["id"], "Unrelated?", "phi3.5-mini"))
        with sqlite3.connect(self.database) as connection:   # the LLM answer took 900 ms, the fallback 1 ms
            connection.execute("UPDATE messages SET response_ms = CASE WHEN runtime_model IS NULL THEN 1 ELSE 900 END "
                               "WHERE role = 'assistant'")
        connection.close()
        with patch.object(evaluation_export.quiz_store, "_connect", lambda: conversation_store._connect()):
            export = evaluation_export.build_export(self.user["id"], resolve_evidence=False)
        [model] = export["documents"][0]["models"]
        llm, fallback = model["chat_answers"]
        self.assertEqual((llm["answer_source"], llm["llm_generated"], llm["runtime_model"]),
                         ("llm", True, ALL_REFS["phi3.5-mini"]))
        self.assertEqual((fallback["answer_source"], fallback["llm_generated"], fallback["runtime_model"]),
                         ("fallback", False, None))
        self.assertEqual(fallback["answer"], rag_service.NO_CONTEXT_ANSWER)
        self.assertEqual(fallback["grounding_status"], "insufficient_context")
        self.assertEqual(fallback["citations"], [])
        self.assertEqual(llm["citations"][0]["page"], "3")
        self.assertEqual((model["counts"]["chat_answers"], model["counts"]["chat_fallback_answers"]), (2, 1))
        self.assertEqual(model["chat_response_ms"], {"answers_timed": 1, "mean": 900, "min": 900, "max": 900})
        markdown = evaluation_export.render_markdown(export)
        self.assertIn("(fallback answer, no model call)", markdown)
        self.assertIn("| `phi3.5-mini` | 0 | 0 | 0 | 0 | 0 | 2 (1) | 0.9 s (900 ms) |", markdown)

    def test_answers_saved_before_models_were_recorded_export_as_unknown(self):
        with closing(sqlite3.connect(self.database)) as connection, connection:
            connection.execute("INSERT INTO messages (id, conversation_id, role, content, created_at) VALUES "
                               "('legacy', ?, 'assistant', 'Old answer', '2025-01-01T00:00:00+00:00')",
                               (self.conversation["id"],))
        with patch.object(evaluation_export.quiz_store, "_connect", lambda: conversation_store._connect()):
            export = evaluation_export.build_export(self.user["id"], resolve_evidence=False)
        [model] = export["documents"][0]["models"]
        self.assertEqual(model["model_id"], "unknown")
        self.assertEqual((model["chat_answers"][0]["answer_source"], model["chat_answers"][0]["llm_generated"]),
                         ("unknown", None))
        self.assertIsNone(model["chat_response_ms"])


class NewModelQuizPrerequisiteTests(QuizDbTestCase):
    """The harness saves Qwen's ten flashcards for DOC. Each new model still needs its OWN flashcards
    before it can generate a quiz, and then builds from exactly those."""

    def body(self, model_id):
        return {"document_id": DOC, "assessment_scope": "document", "difficulty": "easy", "quiz_name": "Q",
                "model_id": model_id}

    def test_each_new_model_needs_and_uses_only_its_own_flashcards(self):
        for model_id, (label, _reference) in NEW_MODELS.items():
            with self.subTest(model_id=model_id):
                with patch("backend.api.quiz_generation.generate_quiz", side_effect=AssertionError("must not generate")), \
                     patch("backend.api.quiz_generation.prepare_generation_model"):
                    refused = self.client.post("/api/quiz/generate", json=self.body(model_id))
                self.assertEqual(refused.status_code, 409)
                self.assertIn(f"Create Flashcards first with {label}", refused.json()["detail"])
                self.assertEqual(self.client.get(f"/api/quizzes?model_id={model_id}").json()[0]["flashcard_count"], 0)
                save_model_cards(self.owner, model_id)
                self.assertEqual(self.client.get(f"/api/quizzes?model_id={model_id}").json()[0]["flashcard_count"], 6)
                with patch("backend.api.quiz_generation.generate_quiz", return_value=quiz_result(model_id)) as generate, \
                     patch("backend.api.quiz_generation.prepare_generation_model"):
                    accepted = self.client.post("/api/quiz/generate", json=self.body(model_id))
                self.assertEqual(accepted.status_code, 200, accepted.text)
                self.assertEqual(generate.call_args.kwargs["flashcard_model_id"], model_id)
                self.assertEqual(generate.call_args.kwargs["model_id"], ALL_REFS[model_id])
        # Qwen's own count never changed while the others gained theirs.
        self.assertEqual(self.client.get("/api/quizzes?model_id=qwen-2.5-7b").json()[0]["flashcard_count"], 10)


if __name__ == "__main__":
    unittest.main()
