"""Regression tests for Turath Qdrant payload index provisioning."""

import unittest

from qdrant_client.http import models

from services.ai_rag_engine.app.turath_rag.storage.qdrant_client_manager import (
    TurathQdrantManager,
)


class _FakeQdrantClient:
    def __init__(self):
        self.created = []

    def create_payload_index(self, collection_name, field_name, field_schema):
        self.created.append((collection_name, field_name, field_schema))


class QdrantPayloadIndicesTests(unittest.TestCase):
    def test_setup_payload_indices_creates_child_index_as_integer(self):
        manager = object.__new__(TurathQdrantManager)
        manager.client = _FakeQdrantClient()

        manager._setup_payload_indices("c1_zad_fiqh")

        created = {
            field_name: schema
            for collection_name, field_name, schema in manager.client.created
            if collection_name == "c1_zad_fiqh"
        }
        self.assertEqual(created.get("child_index"), models.PayloadSchemaType.INTEGER)
        self.assertEqual(created.get("parent_id"), models.PayloadSchemaType.KEYWORD)
        self.assertEqual(created.get("book_id"), models.PayloadSchemaType.INTEGER)


if __name__ == "__main__":
    unittest.main()
