"""Flashcard sets as a feature: cache-only lookups, owner-scoped reuse, cache identity, learner card CRUD."""

import unittest

from backend import flashcard_service, flashcard_store
from flashcard_fixtures import (
    DOCUMENT_ID, GOOD_REPLY_CARDS, MODEL_ID, RUNTIME_MODEL, FlashcardStoreTestCase, ScriptedLlm,
)


class FlashcardFeatureTests(FlashcardStoreTestCase):
    def identity(self, **changes):
        return {"owner_id": self.owner, "document_id": DOCUMENT_ID, "document_hash": "hash-1",
                "topic_schema_version": 2, "flashcard_version": flashcard_service.FLASHCARD_VERSION,
                "model_id": MODEL_ID, "runtime_model": RUNTIME_MODEL, "topic_ids": flashcard_service.DOCUMENT_SCOPE,
                **changes}

    def test_one_call_document_order_and_identity(self):
        result = self.generate()
        self.assertEqual((len(ScriptedLlm.prompts), result["llm_calls"]), (1, 1))
        self.assertEqual(len(result["cards"]), GOOD_REPLY_CARDS)
        self.assertEqual([card["topic_name"] for card in result["cards"]], ["Dynamic Arrays"] * 3 + ["Binary Heaps"] * 2)
        self.assertEqual((result["model_id"], result["runtime_model"], result["flashcard_language"]),
                         (MODEL_ID, RUNTIME_MODEL, "auto"))

    def test_cache_only_lookup_reports_missing_cards_without_generating_and_finds_saved_ones(self):
        missing = self.cached(cache_only=True)
        self.assertEqual((missing["status"], missing["cards"], missing["llm_calls"]), ("not_generated", [], 0))
        self.generate()
        found = self.cached(cache_only=True)
        other_language = self.cached(cache_only=True, language="vietnamese")
        self.assertTrue(found["cache_hit"]); self.assertEqual(len(found["cards"]), GOOD_REPLY_CARDS)
        self.assertEqual(other_language["status"], "not_generated")

    def test_compatible_cache_hit_uses_zero_calls_and_is_owner_scoped(self):
        first = self.generate()
        cached = self.cached()
        self.assertTrue(cached["cache_hit"]); self.assertEqual(cached["llm_calls"], 0)
        self.assertTrue(all(card["owner_id"] == self.owner for card in first["cards"]))
        self.assertIsNone(flashcard_store.get_compatible_flashcards(self.identity(owner_id=self.other_owner)))
        self.assertEqual(self.cached(owner=self.other_owner, cache_only=True)["status"], "not_generated")

    def test_card_crud_is_owner_scoped_and_uses_authoritative_topic_name(self):
        generated = self.generate()
        fields = flashcard_service.authoritative_card_fields(self.owner, DOCUMENT_ID, "heaps")
        card = flashcard_store.add_flashcard(self.owner, DOCUMENT_ID, generated["set_id"], {
            **fields, "front": "Manual front", "back": "Manual back", "source_chunk_ids": [],
        })
        updated = flashcard_store.update_flashcard(self.owner, DOCUMENT_ID, card["flashcard_id"], {
            "front": "Edited front", "back": "Edited back", "is_favorite": True,
        })
        self.assertEqual((updated["front"], updated["back"]), ("Edited front", "Edited back"))
        self.assertTrue(updated["is_favorite"]); self.assertEqual(updated["topic_name"], "Binary Heaps")
        persisted = flashcard_store.list_flashcards(self.owner, DOCUMENT_ID, generated["set_id"])
        self.assertEqual(next(item for item in persisted if item["flashcard_id"] == card["flashcard_id"]), updated)
        with self.assertRaisesRegex(ValueError, "not found"):
            flashcard_store.update_flashcard(self.other_owner, DOCUMENT_ID, card["flashcard_id"], {"front": "stolen"})
        flashcard_store.delete_flashcard(self.owner, DOCUMENT_ID, card["flashcard_id"])
        self.assertNotIn(card["flashcard_id"], {
            item["flashcard_id"] for item in flashcard_store.list_flashcards(self.owner, DOCUMENT_ID, generated["set_id"])
        })
        with self.assertRaisesRegex(ValueError, "Topic not found"):
            flashcard_service.authoritative_card_fields(self.owner, DOCUMENT_ID, "missing")

    def test_cache_identity_bypasses_stale_document_schema_model_and_version(self):
        generated = self.generate()
        self.assertEqual(flashcard_store.get_compatible_flashcards(self.identity())["set_id"], generated["set_id"])
        variants = [
            {"document_hash": "hash-2"}, {"topic_schema_version": 3},
            {"model_id": "model-b"}, {"runtime_model": "runtime-model-b"},
            {"flashcard_version": "grounded_flashcards_v3"}, {"topic_ids": ["heaps"]},
            {"flashcard_language": "english"},
        ]
        for change in variants:
            with self.subTest(change=change):
                self.assertIsNone(flashcard_store.get_compatible_flashcards(self.identity(**change)))

    def test_regenerate_always_calls_the_model_and_saves_a_new_set(self):
        first = self.generate()
        second = self.generate(regenerate=True)
        self.assertEqual(len(ScriptedLlm.prompts), 1)
        self.assertNotEqual(first["set_id"], second["set_id"])
        self.assertEqual(self.cached()["set_id"], second["set_id"])

    def test_invalid_language_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "language must be one of"):
            self.generate(language="klingon")


if __name__ == "__main__":
    unittest.main()
