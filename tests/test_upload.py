import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

import vector_store


PDF = b"%PDF-1.7\nmock content\n%%EOF"


@pytest.fixture
def uploads(monkeypatch):
    # Keep the real indexing helper, replacing both stores and all model loaders.
    client = Mock()
    dense, hybrid = Mock(), Mock()
    stores = Mock(return_value=(dense, hybrid))
    paths = []

    def parse(path, **kwargs):
        paths.append(path)
        assert path.read_bytes() == PDF
        return [SimpleNamespace(metadata={"chunk_id": path.stem})]

    loader = Mock(side_effect=parse)
    monkeypatch.setattr(vector_store, "DocumentConverter", Mock())
    monkeypatch.setattr(vector_store, "HybridChunker", Mock())
    monkeypatch.setattr(vector_store, "load_documents", loader)
    monkeypatch.setattr(vector_store, "create_document_stores", stores)
    monkeypatch.setitem(sys.modules, "entity_store", Mock(get_qdrant_client=Mock(return_value=client)))
    monkeypatch.setitem(sys.modules, "workflow", Mock())
    monkeypatch.setitem(sys.modules, "source_resolver", Mock())
    monkeypatch.delitem(sys.modules, "api", raising=False)
    import api
    sys.modules.pop("api")

    with TestClient(api.app) as http:
        yield SimpleNamespace(http=http, loader=loader, stores=stores, paths=paths,
                              client=client, dense=dense, hybrid=hybrid)
    assert all(not path.parent.exists() for path in paths)
    client.close.assert_not_called()


def pdf(name="report.pdf", data=PDF, mime="application/pdf"):
    return ("files", (name, data, mime))


def test_same_name_uploads_are_distinct_and_searchable(uploads):
    file = pdf("../../my report.PDF")
    response = uploads.http.post("/upload", files=[file, file])
    assert response.status_code == 200
    first, second = response.json()["documents"]
    assert first["filename"] == second["filename"] == "my_report.PDF"
    assert first["document_id"] != second["document_id"]
    assert len(set(uploads.paths)) == 2
    uploads.stores.assert_called_once_with(uploads.client)
    for store in (uploads.dense, uploads.hybrid):
        assert store.add_documents.call_count == 2
        for call, item in zip(store.add_documents.call_args_list, [first, second]):
            assert item["status"] == "indexed"
            assert item["chunk_count"] == 1
            metadata = call.kwargs["documents"][0].metadata
            assert metadata["document_id"] == item["document_id"]
            assert metadata["source_filename"] == item["filename"]


def test_file_count_limit(uploads):
    assert uploads.http.post("/upload", files=[pdf()] * 11).status_code == 400
    uploads.loader.assert_not_called()
    assert uploads.http.post("/upload", files=[pdf()] * 10).status_code == 200


def test_invalid_files_never_reach_docling(uploads):
    files = [pdf("bad.txt"), pdf(mime="text/plain"), pdf(data=b"fake"),
             pdf(data=b"%PDF-1.7\ntruncated"), pdf(data=b"")]
    response = uploads.http.post("/upload", files=files)
    assert response.status_code == 400
    assert all(item["status"] == "rejected" for item in response.json()["detail"])
    uploads.loader.assert_not_called()


def test_size_limit(uploads):
    oversized = b"%PDF-" + b"x" * (20 * 1024 * 1024 - 9) + b"%%EOF"
    response = uploads.http.post("/upload", files=[pdf(data=oversized)])
    assert response.status_code == 400
    assert "20 MB" in response.json()["detail"][0]["error"]
    uploads.loader.assert_not_called()


def test_partial_failure_keeps_valid_file_and_cleans_up(uploads):
    parse = uploads.loader.side_effect

    def fail_first(path, **kwargs):
        chunks = parse(path, **kwargs)
        if len(uploads.paths) == 1:
            raise ValueError("private parser details")
        return chunks

    uploads.loader.side_effect = fail_first
    response = uploads.http.post("/upload", files=[pdf(), pdf(data=b"bad"), pdf()])
    assert response.status_code == 200
    assert "private" not in response.text
    assert [d["status"] for d in response.json()["documents"]] == ["failed", "rejected", "indexed"]
    uploads.hybrid.add_documents.assert_called_once()


def test_no_chunks(uploads):
    uploads.loader.side_effect = None
    uploads.loader.return_value = []
    assert uploads.http.post("/upload", files=[pdf()]).status_code == 400
    uploads.stores.assert_not_called()


def test_partial_index_write_rolls_back_only_new_points(uploads):
    uploads.hybrid.add_documents.side_effect = RuntimeError("index unavailable")
    response = uploads.http.post("/upload", files=[pdf()])
    assert response.status_code == 500
    ids = uploads.dense.add_documents.call_args.kwargs["ids"]
    assert uploads.client.delete.call_count == 2
    for name in (vector_store.DENSE_COLLECTION, vector_store.HYBRID_COLLECTION):
        uploads.client.delete.assert_any_call(collection_name=name, points_selector=ids)
