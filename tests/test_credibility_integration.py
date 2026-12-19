"""Offline ingestion/resolver integration; provider is mocked, no API calls."""

import json
from datetime import datetime, timezone
from unittest.mock import Mock


def test_provider_metadata_persistence_and_cache(monkeypatch, tmp_path):
    import web_tools as web
    url = "https://education.gov.au/report"
    client = Mock()
    client.search.return_value = {"results": [{"url": url, "title": "Provider title", "content": "Snippet",
        "published_date": datetime.now(timezone.utc).date().isoformat(), "byline": "Research team"}]}
    client.extract.return_value = {"results": [{"url": url, "raw_content": "Exact original text"}]}
    monkeypatch.setattr(web, "get_tavily_client", lambda: client)
    monkeypatch.setattr(web, "EVIDENCE_DIR", tmp_path)
    monkeypatch.setattr(web, "_fetched_articles", {})
    monkeypatch.setattr(web, "_search_metadata", {})
    search = web.search_web.invoke({"query": "retention"})
    assert set(search["results"][0]) == {"title", "url", "snippet"}
    saved = web.fetch_article.invoke({"url": url})
    assert set(saved) == {"status", "source_id", "url", "title"}
    path = tmp_path / f"{saved['source_id']}.json"
    data = json.loads(path.read_text())
    assert data["title"] == "Provider title" and data["author"] == "Research team"
    assert data["credibility_score"] == 1
    assert data["body_text"] == "Exact original text"
    assert data["metadata_provenance"]["published_date"] == "tavily_search_estimated_published_or_updated"
    assert web.fetch_article.invoke({"url": url}) == {**saved, "cached": True}
    client.extract.assert_called_once_with(urls=[url], include_published_date=True)


def test_resolver_propagates_web_scores_but_not_database_or_pdf(monkeypatch, tmp_path):
    import source_resolver as resolver
    from credibility import assess_credibility
    web_id, sql_id = "a" * 32, "b" * 32
    web_dir, sql_dir = tmp_path / "web", tmp_path / "sql"
    web_dir.mkdir()
    sql_dir.mkdir()
    metadata = assess_credibility("https://university.edu.au", as_of="2026-12-03")
    (web_dir / f"{web_id}.json").write_text(json.dumps({"source_id": web_id, "body_text": "Text", **metadata}))
    (sql_dir / f"{sql_id}.json").write_text(json.dumps({"source_id": sql_id, "rows": [], "query": "SELECT 1", "row_count": 0, "retrieved_at": "2026-12-03"}))
    monkeypatch.setattr(resolver, "WEB_DIR", web_dir)
    monkeypatch.setattr(resolver, "SQL_DIR", sql_dir)
    assert resolver.read_source(web_id)["metadata"] == metadata
    assert resolver.read_source(sql_id)["metadata"].get("credibility_score") is None
    client = Mock(collection_exists=Mock(return_value=True))
    monkeypatch.setattr(resolver, "get_qdrant_client", lambda: client)
    monkeypatch.setattr(resolver, "get_chunks_by_ids", lambda **kwargs: {"chunks": [{"text": "PDF", "source": "report.pdf", "page": 1, "section": "Overview"}]})
    assert resolver.read_source("c" * 16)["metadata"].get("credibility_score") is None


def test_direct_extraction_preserves_available_metadata(monkeypatch, tmp_path):
    import web_tools as web
    client = Mock()
    client.extract.return_value = {"results": [{"url": "https://news.example/story", "title": "Actual title",
        "raw_content": "Actual text", "published_date": "2025-01-01", "author": "Reporter"}]}
    monkeypatch.setattr(web, "get_tavily_client", lambda: client)
    monkeypatch.setattr(web, "EVIDENCE_DIR", tmp_path)
    monkeypatch.setattr(web, "_fetched_articles", {})
    monkeypatch.setattr(web, "_search_metadata", {})
    saved = web.fetch_article.invoke({"url": "https://news.example/story"})
    data = json.loads((tmp_path / f"{saved['source_id']}.json").read_text())
    assert data["published_date"] == "2025-01-01" and data["author"] == "Reporter"
    assert data["metadata_provenance"]["author"] == "tavily_extract"


def test_ingestion_does_not_infer_missing_metadata(monkeypatch, tmp_path):
    import web_tools as web
    monkeypatch.setattr(web, "EVIDENCE_DIR", tmp_path)
    saved = web.save_web_source("https://agency.gov.au/report", "Report 2025", "By someone, published sometime")
    data = json.loads((tmp_path / f"{saved['source_id']}.json").read_text())
    assert data["published_date"] is None and data["author"] is None
    assert data["retrieved_at"] and data["credibility_score"] == .6
