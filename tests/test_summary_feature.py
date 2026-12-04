import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend import auth_store, indexed_document_store, summary_service, summary_store
from frontend_source import frontend_script_text


REPLY = """# Document Overview
Whole document overview.

## Queues
Queues are first in first out.

## Stacks
Stacks are last in first out.

# Key Takeaways
- First grounded point
- Second grounded point
- Third grounded point
- Fourth grounded point
"""


class FakeResponse:
    def __init__(self, content, input_tokens, output_tokens):
        self.content = content
        self.usage_metadata = {"input_tokens": input_tokens, "output_tokens": output_tokens}
        self.response_metadata = {}


class FakeLlm:
    responses = []
    prompts = []

    def __init__(self, **_kwargs):
        pass

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return self.responses.pop(0)


class SummaryFeatureTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.db = Path(self.temp.name) / "summary.db"
        self.patches = [
            patch.object(auth_store, "DATABASE_PATH", self.db),
            patch.object(indexed_document_store, "DATABASE_PATH", self.db),
            patch.object(summary_store, "DATABASE_PATH", self.db),
            patch.object(indexed_document_store, "INDEXED_FILES_PATH", Path(self.temp.name) / "missing.json"),
        ]
        for item in self.patches:
            item.start()
        self.alice = auth_store.create_user("Alice", "alice-summary@example.com", "long-password-a")["id"]
        self.bob = auth_store.create_user("Bob", "bob-summary@example.com", "long-password-b")["id"]
        for owner in (self.alice, self.bob):
            indexed_document_store.upsert_indexed_document(owner, "lecture.pdf", {
                "hash": "hash-v1", "chunks": 2, "path": "lecture.pdf", "topic_schema_version": 3,
                "topics": [{"topic_id": "topic_b", "name": "Second in source"},
                           {"topic_id": "topic_a", "name": "First alphabetically"}],
            })

    def tearDown(self):
        for item in reversed(self.patches):
            item.stop()
        self.temp.cleanup()

    @staticmethod
    def chunks(document_id, owner_id):
        return [{"content": text, "metadata": {"owner_id": owner_id, "document_id": document_id, "page": page,
                                               "start_index": 0, "chunk_id": f"c{page}", "chunk": page}}
                for page, text in enumerate(("Queues are first in first out.", "Stacks are last in first out."))]

    def generate(self, owner=None, model="model-a", regenerate=False):
        FakeLlm.responses = [FakeResponse(REPLY, 100, 30)]
        FakeLlm.prompts = []
        with patch.object(summary_service, "ChatOllama", FakeLlm), \
             patch.object(summary_service, "get_document_chunks", side_effect=self.chunks) as retrieval, \
             patch.object(summary_service, "resolve_generation_model", return_value=f"runtime-{model}"):
            result = summary_service.generate_document_summary(
                owner or self.alice, "lecture.pdf", model_id=model, regenerate=regenerate
            )
        return result, retrieval.call_args_list, list(FakeLlm.prompts)

    def test_cache_only_lookup_reports_a_missing_summary_without_generating_anything(self):
        """The screen asks "does it exist?" before offering Generate: no model call, no retrieval."""
        with patch.object(summary_service, "ChatOllama") as llm,              patch.object(summary_service, "get_document_chunks") as retrieval,              patch.object(summary_service, "resolve_generation_model", return_value="runtime-model-a"):
            missing = summary_service.generate_document_summary(self.alice, "lecture.pdf", model_id="model-a", cache_only=True)
        self.assertEqual((missing["status"], missing["cache_hit"], missing["model_id"]), ("not_generated", False, "model-a"))
        llm.assert_not_called(); retrieval.assert_not_called()

    def test_cache_only_lookup_returns_a_saved_summary_of_the_same_model_only(self):
        self.generate(model="model-a")
        with patch.object(summary_service, "ChatOllama") as llm,              patch.object(summary_service, "resolve_generation_model", side_effect=lambda model: f"runtime-{model}"):
            same = summary_service.generate_document_summary(self.alice, "lecture.pdf", model_id="model-a", cache_only=True)
            other = summary_service.generate_document_summary(self.alice, "lecture.pdf", model_id="model-b", cache_only=True)
        self.assertTrue(same["cache_hit"]); self.assertEqual(same["final_summary"]["overview"], "Whole document overview.")
        self.assertEqual(other["status"], "not_generated")
        llm.assert_not_called()

    def save_previous_format_summary(self, document_id="lecture.pdf"):
        """A summary saved before topic batching / derived sections (format v3)."""
        return summary_store.save_summary({
            "owner_id": self.alice, "document_id": document_id, "document_hash": "hash-v1", "topic_schema_version": 3,
            "summary_version": summary_service.PREVIOUS_STRUCTURED_SUMMARY_VERSIONS[0],
            "model_id": "model-a", "runtime_model": "runtime-model-a",
        }, [{"topic_id": "topic_b", "overview": "Saved earlier.", "subsections": []}],
           {"overview": "Saved earlier overview.", "key_takeaways": ["a", "b", "c", "d"]}, {})

    def test_a_structured_documents_previous_format_summary_is_kept_without_regenerating(self):
        saved = self.save_previous_format_summary()
        with patch.object(summary_service, "ChatOllama") as llm, \
             patch.object(summary_service, "resolve_generation_model", return_value="runtime-model-a"):
            cached = summary_service.generate_document_summary(self.alice, "lecture.pdf", model_id="model-a")
        llm.assert_not_called()
        self.assertTrue(cached["cache_hit"])
        self.assertEqual(cached["summary_id"], saved["summary_id"])
        # The Planner / Study Pack also still sees it as the document's summary.
        info = summary_store.get_latest_summary_info(self.alice, "lecture.pdf", "hash-v1", 3,
                                                     summary_service.accepted_summary_versions(
                                                         indexed_document_store.get_indexed_document(self.alice, "lecture.pdf")["topics"]))
        self.assertEqual(info["summary_id"], saved["summary_id"])

    def test_regenerating_saves_the_current_format_which_then_wins(self):
        self.save_previous_format_summary()
        result, _retrieval, _prompts = self.generate(model="model-a", regenerate=True)
        self.assertEqual(result["summary_version"], summary_service.SUMMARY_VERSION)
        with patch.object(summary_service, "resolve_generation_model", return_value="runtime-model-a"):
            cached = summary_service.generate_document_summary(self.alice, "lecture.pdf", model_id="model-a", cache_only=True)
        self.assertEqual((cached["summary_id"], cached["summary_version"]), (result["summary_id"], summary_service.SUMMARY_VERSION))

    def test_an_unstructured_documents_previous_format_summary_is_not_reused(self):
        indexed_document_store.upsert_indexed_document(self.alice, "notes.pdf", {
            "hash": "hash-v1", "chunks": 2, "path": "notes.pdf", "topic_schema_version": 3,
            "topics": [{"topic_id": "topic_document_overview", "name": "Document overview"}],   # no subtopics
        })
        self.save_previous_format_summary("notes.pdf")   # v3 had no subsections for such documents
        with patch.object(summary_service, "ChatOllama") as llm, \
             patch.object(summary_service, "resolve_generation_model", return_value="runtime-model-a"):
            missing = summary_service.generate_document_summary(self.alice, "notes.pdf", model_id="model-a", cache_only=True)
        llm.assert_not_called()
        self.assertEqual(missing["status"], "not_generated")

    def test_short_document_uses_one_call_over_its_own_text_in_source_order(self):
        result, retrievals, prompts = self.generate()
        self.assertEqual(len(prompts), 1)
        self.assertEqual([call.args for call in retrievals], [("lecture.pdf", self.alice)])   # whole document, this owner only
        self.assertLess(prompts[0].index("Queues are first in first out."), prompts[0].index("Stacks are last in first out."))
        for topic_marker in ("topic_a", "topic_b", "Second in source", "First alphabetically", self.alice):
            self.assertNotIn(topic_marker, prompts[0])   # extracted topics play no role
        self.assertIn("using ONLY the DOCUMENT TEXT", prompts[0])
        self.assertIn("Add no outside knowledge", prompts[0])
        self.assertIn("definition, principle, property, formula", prompts[0])
        self.assertEqual([item["topic_name"] for item in result["topic_summaries"]], ["Queues", "Stacks"])
        self.assertEqual(result["final_summary"]["overview"], "Whole document overview.")
        self.assertEqual(len(result["final_summary"]["key_takeaways"]), 4)
        self.assertEqual((result["metrics"]["llm_calls"], result["metrics"]["usage"]["input_tokens"]), (1, 100))

    def test_document_without_extracted_topics_is_summarized(self):
        document = indexed_document_store.get_indexed_document(self.alice, "lecture.pdf")
        indexed_document_store.upsert_indexed_document(self.alice, "lecture.pdf", {**document, "topics": []})
        result, _retrievals, _prompts = self.generate(regenerate=True)
        self.assertEqual(len(result["topic_summaries"]), 2)

    def test_document_without_indexed_text_is_reported_without_calling_the_model(self):
        with patch.object(summary_service, "ChatOllama") as llm, \
             patch.object(summary_service, "get_document_chunks", return_value=[]), \
             patch.object(summary_service, "resolve_generation_model", return_value="runtime-model-a"), \
             self.assertRaisesRegex(ValueError, "no indexed text"):
            summary_service.generate_document_summary(self.alice, "lecture.pdf", model_id="model-a")
        llm.assert_not_called()

    def test_cache_reuse_regeneration_and_model_staleness(self):
        first, _retrievals, _prompts = self.generate()
        with patch.object(summary_service, "get_document_chunks") as retrieval, \
             patch.object(summary_service, "ChatOllama") as llm, \
             patch.object(summary_service, "resolve_generation_model", return_value="runtime-model-a"):
            cached = summary_service.generate_document_summary(self.alice, "lecture.pdf", model_id="model-a")
        self.assertTrue(cached["cache_hit"])
        retrieval.assert_not_called(); llm.assert_not_called()
        regenerated, _retrievals, prompts = self.generate(regenerate=True)
        self.assertEqual(len(prompts), 1)
        self.assertEqual(regenerated["version_number"], first["version_number"] + 1)
        changed_model, _retrievals, prompts = self.generate(model="model-b")
        self.assertEqual(len(prompts), 1)
        self.assertEqual(changed_model["model"], "model-b")

    def test_frontend_renders_structured_notes_and_one_final_takeaway_block(self):
        script = frontend_script_text()
        styles = (Path(__file__).parents[1] / "frontend" / "styles.css").read_text(encoding="utf-8")
        self.assertIn("function renderSummaryContent(content)", script)
        self.assertIn('content.type === "paragraph"', script)
        self.assertIn('content.type === "bullets"', script)
        self.assertIn('content.type === "table"', script)
        self.assertIn("topic.subsections || []", script)
        self.assertIn('title = "Summary & Key Takeaways"', script)
        self.assertNotIn("topic.key_takeaways", script)
        self.assertIn(".summary-table-wrap", styles)
        self.assertIn("overflow-x:auto", styles)

    def test_store_is_owner_scoped_and_schema_contains_compatibility_identity(self):
        alice, _retrievals, _prompts = self.generate(self.alice)
        bob, _retrievals, _prompts = self.generate(self.bob)
        self.assertNotEqual(alice["summary_id"], bob["summary_id"])
        identity = {"owner_id": self.alice, "document_id": "lecture.pdf", "document_hash": "hash-v1",
                    "topic_schema_version": 3, "summary_version": summary_service.SUMMARY_VERSION,
                    "model_id": "model-a", "runtime_model": "runtime-model-a"}
        self.assertEqual(summary_store.get_compatible_summary(identity)["owner_id"], self.alice)
        for changed in (
            {"document_hash": "hash-v2"}, {"topic_schema_version": 4},
            {"summary_version": "new-prompt-version"}, {"runtime_model": "new-runtime-model"},
        ):
            self.assertIsNone(summary_store.get_compatible_summary({**identity, **changed}))
        connection = sqlite3.connect(self.db)
        try:
            columns = {row[1] for row in connection.execute("PRAGMA table_info(document_summaries)")}
        finally:
            connection.close()
        self.assertTrue({"owner_id", "document_id", "document_hash", "topic_schema_version",
                         "summary_version", "model_id", "topic_summaries_json", "final_summary_json"} <= columns)


if __name__ == "__main__":
    unittest.main()
