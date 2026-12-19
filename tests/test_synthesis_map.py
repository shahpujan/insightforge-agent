"""Offline tests for Map failures and empty extraction."""
import asyncio
from unittest.mock import Mock

import httpx
import pytest
from groq import BadRequestError

import synthesis_agent as synthesis
from synthesis_schema import SourceFindings


@pytest.fixture
def chain(monkeypatch):
    monkeypatch.setattr(synthesis, "read_source", lambda sid: {
        "status": "success", "source_type": "web", "content": "An EV maker expanded in Europe."
    })
    model = Mock()
    monkeypatch.setattr(synthesis, "create_map_chain", lambda: model)
    return model


def blocked():
    return BadRequestError("private provider details", body={"error": {"code": "spend_limit_reached"}},
                           response=httpx.Response(400, request=httpx.Request("POST", "https://example.invalid")))


def test_map_spend_limit_is_not_empty_evidence(chain):
    chain.invoke.side_effect = blocked()
    with pytest.raises(ValueError, match="spend_limit_reached") as error:
        asyncio.run(synthesis.synthesize_sources(["a", "b"], "EVs"))
    assert "private provider details" not in str(error.value)
    assert chain.invoke.call_count <= 2


def test_map_empty_claims_and_other_errors_are_distinct(chain):
    chain.invoke.side_effect = [SourceFindings(claims=[]), ValueError("private source text")]
    with pytest.raises(ValueError, match="1 failed, 1 empty") as error:
        asyncio.run(synthesis.synthesize_sources(["a", "b"], "EVs"))
    assert "private source text" not in str(error.value)
    assert "spend_limit_reached" not in str(error.value)


def test_partial_map_preserves_valid_claims(chain):
    chain.invoke.side_effect = [SourceFindings(claims=[dict(
        entity="EV maker", claim="Expanded in Europe", theme="EVs",
        evidence_excerpt="An EV maker expanded in Europe.", relevance_score=.9
    )]), blocked()]
    result = asyncio.run(synthesis.process_sources_parallel(["a", "b"], "EVs", max_concurrency=1))
    assert result["total_claims"] == 1
    assert result["mapped_evidence"][0]["source_id"] == "a"
    assert result["failed_sources"][0]["source_id"] == "b"
