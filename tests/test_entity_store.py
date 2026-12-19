"""Newly added 2026-11-06: offline entity persistence and retrieval tests."""

import json
import uuid
from unittest.mock import Mock

import numpy as np
import pytest
from qdrant_client import QdrantClient

import entity_store as store
import entity_tools as tools
from utils import get_entity_extractor_tools


class FakeEmbeddings:
    """Predictable vectors test plumbing; real semantic quality is tested live."""

    def get_sentence_embedding_dimension(self):
        return 3

    def encode(self, texts, normalize_embeddings=True):
        def vector(text):
            return [1., 0., 0.] if "scholarship" in text.lower() else [0., 1., 0.]
        return np.array(vector(texts) if isinstance(texts, str) else [vector(t) for t in texts])


@pytest.fixture
def memory_store(monkeypatch):
    client = QdrantClient(":memory:")
    monkeypatch.setattr(store, "get_qdrant_client", lambda: client)
    monkeypatch.setattr(store, "get_embedding_model", FakeEmbeddings)
    yield client
    client.close()


@pytest.fixture
def source(tmp_path, monkeypatch):
    evidence = tmp_path / "evidence"
    graphs = tmp_path / "graphs"
    evidence.mkdir()
    graphs.mkdir()
    # Unified source resolution owns the evidence directory now.
    import source_resolver
    monkeypatch.setattr(source_resolver, "WEB_DIR", evidence)
    monkeypatch.setattr(tools, "ENTITY_DIR", graphs)
    source_id = uuid.uuid4().hex
    (evidence / f"{source_id}.json").write_text(
        json.dumps({"source_id": source_id, "url": "https://example.org/report", "body_text": "Scholarship funding"}),
        encoding="utf-8",
    )
    return source_id, graphs


ENTITIES = [
    {"id": "E1", "name": "Scholarship Fund", "type": "Program", "description": "Scholarship support"},
    {"id": "E2", "name": "Space Lab", "type": "Organisation", "description": "Rocket engineering"},
]
RELATIONSHIPS = [{"source": "E1", "target": "E2", "type": "funds"}]


def test_save_json_and_index(source, memory_store):
    source_id, graphs = source
    result = tools.save_entity_graph.invoke(dict(source_id=source_id, entities=ENTITIES, relationships=RELATIONSHIPS))
    graph = json.loads((graphs / f"{result['graph_id']}.json").read_text(encoding="utf-8"))
    assert graph["entities"] == ENTITIES
    assert graph["relationships"] == RELATIONSHIPS
    assert graph["source_id"] == source_id
    assert result["status"] == result["json_persistence"]["status"] == "saved"
    assert result["qdrant_indexing"]["stored_count"] == 2
    records, _ = memory_store.scroll(store.ENTITY_COLLECTION)
    assert len(records) == 2
    for record in records:
        assert record.payload["graph_id"] == graph["graph_id"]
        assert record.payload["source_url"] == "https://example.org/report"
        assert record.payload["relationships"] == RELATIONSHIPS
        assert record.payload["description"]


def test_search_filter_and_idempotency(memory_store):
    store.store_entities("a", ENTITIES, graph_id="graph-a")
    before, _ = memory_store.scroll(store.ENTITY_COLLECTION)
    store.store_entities("a", ENTITIES, graph_id="graph-a")
    after, _ = memory_store.scroll(store.ENTITY_COLLECTION)
    assert {p.id for p in before} == {p.id for p in after}
    assert memory_store.count(store.ENTITY_COLLECTION).count == 2
    store.store_entities("b", ENTITIES, graph_id="graph-b")
    results = store.search_entities("scholarship", source_id="a")
    assert results[0]["name"] == "Scholarship Fund"
    assert all(r["source_id"] == "a" for r in results)
    assert len(store.search_entities("scholarship", limit=1)) == 1
    assert store.search_entities("scholarship", source_id="missing") == []


@pytest.mark.parametrize("failure_stage", ["get_qdrant_client", "get_embedding_model"])
def test_failure_keeps_json(source, monkeypatch, failure_stage):
    monkeypatch.setattr(store, failure_stage, Mock(side_effect=RuntimeError("unavailable")))
    source_id, graphs = source
    result = tools.save_entity_graph.invoke(dict(source_id=source_id, entities=ENTITIES, relationships=[]))
    assert result["json_persistence"]["status"] == "saved"
    assert result["qdrant_indexing"]["status"] == "error"
    assert json.loads((graphs / f"{result['graph_id']}.json").read_text())["entities"] == ENTITIES


def test_upsert_failure_keeps_json(source, memory_store, monkeypatch):
    monkeypatch.setattr(memory_store, "upsert", Mock(side_effect=RuntimeError("server unavailable")))
    source_id, graphs = source
    result = tools.save_entity_graph.invoke(dict(source_id=source_id, entities=ENTITIES, relationships=[]))
    assert result["qdrant_indexing"]["status"] == "error"
    assert (graphs / f"{result['graph_id']}.json").exists()


def test_empty_and_unnamed_entities(memory_store):
    assert store.store_entities("a", [])["stored_count"] == 0
    assert store.store_entities("a", [{"name": " "}])["stored_count"] == 0


def test_extractor_tool_assignment():
    assert [t.name for t in get_entity_extractor_tools([tools.read_source, tools.save_entity_graph])] == ["read_source", "save_entity_graph"]


def test_invalid_source_does_not_index(monkeypatch):
    index = Mock()
    monkeypatch.setattr(store, "store_entities", index)
    result = tools.save_entity_graph.invoke(dict(source_id="invalid", entities=ENTITIES, relationships=[]))
    assert result["status"] == "error"
    index.assert_not_called()


def test_json_failure_does_not_index(source, monkeypatch):
    source_id, graphs = source
    monkeypatch.setattr(tools, "ENTITY_DIR", graphs / "missing-directory")
    index = Mock()
    monkeypatch.setattr(store, "store_entities", index)
    result = tools.save_entity_graph.invoke(dict(source_id=source_id, entities=ENTITIES, relationships=[]))
    assert result["json_persistence"]["status"] == "error"
    assert result["qdrant_indexing"]["status"] == "skipped"
    index.assert_not_called()


def test_mixed_sources_and_bounded_content(source, memory_store, monkeypatch, tmp_path):
    """Use real saved JSON and an in-memory Qdrant PDF; no model downloads."""
    import source_resolver as resolver
    from qdrant_client import models
    web_id, graphs = source
    sql_id, pdf_id = uuid.uuid4().hex, "1234567890abcdef"
    monkeypatch.setattr(resolver, "SQL_DIR", tmp_path)
    monkeypatch.setattr(resolver, "GRAPH_DIR", graphs)
    monkeypatch.setattr(resolver, "get_qdrant_client", lambda: memory_store)
    (tmp_path / f"{sql_id}.json").write_text(json.dumps({"source_id": sql_id,
        "rows": [{"withdrawals": 7}], "query": "SELECT 7", "row_count": 1,
        "retrieved_at": "2026-11-28"}), encoding="utf-8")
    memory_store.create_collection(resolver.DENSE_COLLECTION, vectors_config=models.VectorParams(size=3, distance=models.Distance.COSINE))
    memory_store.upsert(resolver.DENSE_COLLECTION, [models.PointStruct(
        id=str(uuid.uuid5(uuid.NAMESPACE_URL, pdf_id)), vector=[1., 0., 0.],
        payload={"page_content": "Scholarship " * 1000, "metadata": {"chunk_id": pdf_id}})])
    for source_id in (web_id, sql_id, pdf_id):
        evidence = tools.read_source.invoke({"source_id": source_id})
        assert evidence["status"] == "success"
        if source_id == pdf_id:
            assert evidence["truncated"] and len(evidence["content"]) == 6000
        saved = tools.save_entity_graph.invoke({"source_id": source_id, "entities": ENTITIES, "relationships": []})
        assert saved["qdrant_indexing"]["status"] == "success"
        graph = resolver.read_source(saved["graph_id"])
        assert graph["status"] == "success" and graph["metadata"]["source_id"] == source_id
