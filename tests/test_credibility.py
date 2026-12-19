"""Pure offline credibility/backfill tests: no Qdrant, embeddings or LLM imports."""

from datetime import date, timedelta
import json
from pathlib import Path
import subprocess
import sys

import pytest

from credibility import assess_credibility
from backfill_credibility import backfill_web_evidence

TODAY = date(2026, 12, 3)


@pytest.mark.parametrize("url,category,score", [
    ("https://education.gov.au/report", "government", .6),
    ("https://www.abs.gov.au/report", "government", .6),
    ("https://university.edu.au/report", "academic", .54),
    ("https://college.edu/report", "academic", .54),
    ("https://rand.org/report", "research", .51),
    ("https://reuters.com/report", "news", .45),
    ("https://shop.com.au/report", "commercial", .24),
    ("https://unclassified.example/report", "unknown", .12),
    ("https://gov.au.evil.example/report", "unknown", .12),
    ("https://education.gov.au@evil.example/report", "invalid", 0),
])
def test_domain_classification(url, category, score):
    result = assess_credibility(url, as_of=TODAY)
    assert result["credibility_score"] == pytest.approx(score)
    assert result["credibility_breakdown"]["domain_class"] == category


def test_recent_older_missing_and_custom_classifications():
    new = assess_credibility("https://agency.gov.au", TODAY, "Research team", as_of=TODAY)
    old = assess_credibility("https://agency.gov.au", TODAY - timedelta(days=730), "Research team", as_of=TODAY)
    missing = assess_credibility("https://agency.gov.au", as_of=TODAY)
    assert new["credibility_score"] == 1
    assert old["credibility_score"] == .875
    assert missing["credibility_score"] == .6
    custom = assess_credibility("https://lab.example", as_of=TODAY, domain_rules={"lab.example": "research"})
    assert custom["credibility_score"] == .51


@pytest.mark.parametrize("value,status", [(None, "missing"), ("", "missing"),
    ("2026", "invalid"), ("2026-02-30", "invalid"), (123, "invalid"),
    ({"date": "2026-12-03"}, "invalid"), ("2027-01-01", "future")])
def test_invalid_and_missing_dates(value, status):
    result = assess_credibility("https://agency.gov.au", value, as_of=TODAY)
    assert result["credibility_score"] == .6
    assert result["credibility_breakdown"]["publication_date_status"] == status


@pytest.mark.parametrize("author", [None, "", "  ", "unknown", "Anonymous", False, 42, {"other": "name"}, []])
def test_missing_or_invalid_authors(author):
    assert assess_credibility("https://agency.gov.au", author=author, as_of=TODAY)["credibility_score"] == .6


def test_real_provider_date_and_author_formats():
    result = assess_credibility("https://agency.gov.au", "Thu, 03 Dec 2026 00:00:00 GMT",
                                [{"name": "Research team"}], as_of=TODAY)
    assert result["credibility_score"] == 1


@pytest.mark.parametrize("url", [None, 12, {}, "not-a-url", "file:///report", "http://[broken",
    "https://agency.gov.au:bad", "https://invalid-.gov.au"])
def test_invalid_urls_and_boundaries(url):
    assert assess_credibility(url, as_of=TODAY)["credibility_score"] == 0
    assert 0 <= assess_credibility(url, TODAY, "Author", as_of=TODAY)["credibility_score"] <= 1


def test_backfill_dry_run_idempotency_and_original_preservation(tmp_path):
    source_id = "a" * 32
    path = tmp_path / f"{source_id}.json"
    source = {"source_id": source_id, "url": "https://agency.gov.au/report", "title": "Saved report",
              "body_text": "Original content \u2014 unchanged", "retrieved_at": TODAY.isoformat()}
    path.write_text(json.dumps(source), encoding="utf-8")
    original = path.read_bytes()
    assert backfill_web_evidence(tmp_path, as_of=TODAY)["changed"] == [path.name]
    assert path.read_bytes() == original and not path.with_suffix(".json.bak").exists()
    assert backfill_web_evidence(tmp_path, dry_run=False, as_of=TODAY)["changed"] == [path.name]
    updated = json.loads(path.read_text())
    assert all(updated[key] == value for key, value in source.items())
    assert updated["credibility_score"] == .6  # Retrieval date is NOT publication date.
    assert "published_date" not in updated and "author" not in updated
    assert path.with_suffix(".json.bak").read_bytes() == original
    after = path.read_bytes()
    # Uses the saved assessment date by default, so future runs remain idempotent.
    assert backfill_web_evidence(tmp_path, dry_run=False)["unchanged"] == [path.name]
    assert path.read_bytes() == after


def test_backfill_invalid_records_unchanged(tmp_path):
    path = tmp_path / f"{'b' * 32}.json"
    path.write_text('{"source_id": "mismatch", "body_text": "keep"}')
    original = path.read_bytes()
    assert backfill_web_evidence(tmp_path, dry_run=False)["errors"]
    assert path.read_bytes() == original


def test_pure_modules_do_not_load_heavy_dependencies():
    subprocess.run([sys.executable, "-c",
        "import sys, credibility, backfill_credibility; "
        "assert not {'qdrant_client', 'torch', 'sentence_transformers', 'langchain_groq'}.intersection(sys.modules)"],
        cwd=Path(__file__).resolve().parents[1], check=True)


def test_backfill_refuses_invalid_backup_path(tmp_path):
    source_id = "c" * 32
    path = tmp_path / f"{source_id}.json"
    path.write_text(json.dumps({"source_id": source_id, "url": "https://agency.gov.au", "body_text": "Keep"}))
    original = path.read_bytes()
    path.with_suffix(".json.bak").mkdir()
    assert backfill_web_evidence(tmp_path, dry_run=False)["errors"]
    assert path.read_bytes() == original
