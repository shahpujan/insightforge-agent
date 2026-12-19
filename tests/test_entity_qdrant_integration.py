# Previous description (2026-11-06): opt-in live Qdrant and MiniLM integration.
"""Newly added 2026-11-06: opt-in local Qdrant and MiniLM integration.

Run: $env:RUN_QDRANT_INTEGRATION='1'; uv run pytest test_entity_qdrant_integration.py -q
Uses a temporary collection, leaving application data untouched.
Uses QDRANT_PATH imported by entity_store from vector_store; no server needed.
Stop other clients using that directory before running (local storage locks).
"""

import os
import uuid

import pytest
from qdrant_client import QdrantClient

import entity_store as store


# Previous decorator retained (2026-11-06):
# @pytest.mark.skipif(os.getenv("RUN_QDRANT_INTEGRATION") != "1", reason="Set RUN_QDRANT_INTEGRATION=1 for live Qdrant")
# Newly added 2026-11-06: retain opt-in behaviour for real embeddings/local disk.
@pytest.mark.skipif(os.getenv("RUN_QDRANT_INTEGRATION") != "1", reason="Set RUN_QDRANT_INTEGRATION=1 for local Qdrant")
def test_live_semantic_retrieval_and_idempotency(monkeypatch):
    collection = f"insightforge_entities_test_{uuid.uuid4().hex}"
    # Previous connection retained (2026-11-06):
    # client = QdrantClient(url=store.QDRANT_URL)
    # Newly added 2026-11-06: use the application's configured local storage.
    client = QdrantClient(path=store.QDRANT_PATH)
    monkeypatch.setattr(store, "ENTITY_COLLECTION", collection)
    monkeypatch.setattr(store, "get_qdrant_client", lambda: client)
    entities = [
        {"id": "E1", "name": "Student Support Fund", "type": "Program", "description": "Scholarships and financial aid help disadvantaged students pay university tuition."},
        {"id": "E2", "name": "Orbital Laboratory", "type": "Organisation", "description": "Designs rocket engines and spacecraft for planetary exploration."},
    ]
    try:
        for _ in range(2):
            store.store_entities("test-source-a", entities, graph_id="test-graph-a", source_url="https://example.org", relationships=[])
        assert client.count(collection, exact=True).count == 2
        store.store_entities("test-source-b", entities, graph_id="test-graph-b")
        results = store.search_entities("Help with college fees for low income learners", source_id="test-source-a")
        assert results[0]["name"] == "Student Support Fund"
        assert all(r["source_id"] == "test-source-a" for r in results)
        assert results[0]["graph_id"] == "test-graph-a"
        assert store.search_entities("student aid", source_id="absent") == []
    finally:
        # Previous cleanup retained (2026-11-06):
        # if client.collection_exists(collection):
        #     client.delete_collection(collection)
        # client.close()
        # Newly added 2026-11-06: release the local lock even if cleanup fails.
        try:
            if client.collection_exists(collection):
                client.delete_collection(collection)
        finally:
            client.close()
