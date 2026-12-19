"""Offline Reduce regressions; no model calls or evidence-store writes."""

import copy
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage
from langchain_core.prompts import ChatPromptTemplate

import synthesis_agent as synthesis
from stage_replay import load_stage
from synthesis_prompt import REDUCE_PROMPT
from synthesis_schema import ClaimGroup, ReduceFindings


def group(primary, duplicates=(), conflicts=()):
    return ClaimGroup(theme="Retention", primary_claim_id=primary,
                      duplicate_claim_ids=list(duplicates), conflicting_claim_ids=list(conflicts),
                      conflict_details="Different rates for the same population and year" if conflicts else None)


def reply(findings, finish_reason="stop", parsing_error=None):
    return {"parsed": findings, "parsing_error": parsing_error,
            "raw": AIMessage(content="{}", response_metadata={"finish_reason": finish_reason})}


@pytest.fixture
def evidence():
    return [{"source_id": "original-database-id", "source_type": "database",
             "metadata": {"query": "saved query", "row_count": 2},
             "claims": [{"claim": "2025 withdrawal rate was 10%"},
                        {"claim": "2025 withdrawals numbered 20"}]},
            {"source_id": "original-web-id", "source_type": "web", "metadata": {"title": "Report"},
             "claims": [{"claim": "2025 withdrawal rate was 12%"}]}]


def install_chain(monkeypatch, responses):
    received = []
    def invoke(inputs):
        # Render the real prompt: catches missing count/inventory/feedback variables.
        ChatPromptTemplate.from_template(REDUCE_PROMPT).invoke(inputs)
        received.append(copy.deepcopy(inputs))
        return responses[min(len(received) - 1, len(responses) - 1)]
    chain = Mock(invoke=Mock(side_effect=invoke))
    monkeypatch.setattr(synthesis, "create_reduce_chain", lambda: chain)
    monkeypatch.setattr(synthesis, "load_entity_graphs", lambda ids: [
        {"graph_id": gid, "original_source_id": "original-web-id", "content": {}} for gid in ids])
    return chain, received


def test_all_excluded_retries_without_forcing_irrelevant_claims(monkeypatch, evidence):
    empty = ReduceFindings(excluded_claim_ids=["C001", "C002", "C003"])
    chain, inputs = install_chain(monkeypatch, [reply(empty)])
    with pytest.raises(ValueError, match="no relevant evidence after 3 attempts"):
        synthesis.reduce_claims(evidence, [], "Compare electric vehicles")
    assert chain.invoke.call_count == 3
    assert "no_relevant_evidence" in json.loads(inputs[1]["validation_feedback"])["errors"]


def test_pdf_qualitative_finding_and_valid_exclusion(monkeypatch):
    pdf = [{"source_id": "pdf1", "source_type": "pdf_chunk", "metadata": {},
            "claims": [{"claim": "AI strategy requires human review."}, {"claim": "Office hours vary."}]}]
    valid = ReduceFindings(groups=[ClaimGroup(theme="AI policy", primary_claim_id="C001")],
                           excluded_claim_ids=["C002"])
    chain, _ = install_chain(monkeypatch, [reply(valid)])
    result = synthesis.reduce_claims(pdf, [], "Explain AI policy")
    assert chain.invoke.call_count == 1
    assert result["reduce_findings"] == valid.model_dump()


@pytest.mark.parametrize("run_id,count,retry", [
    ("f5753183-9a1e-4718-b990-91c52d27e331", 157, True),
    ("6a406fed-4880-4270-bca7-03f52896d527", 29, False),
    ("3c66e515-3805-420a-9772-1f6d5143e341", 30, False),
])
def test_saved_web_and_pdf_reduce(monkeypatch, run_id, count, retry):
    path = Path(__file__).resolve().parents[1] / "data" / "writer_runs" / run_id / "reduce_input.json"
    if not path.is_file():
        pytest.skip("Private snapshot unavailable")
    snapshot = load_stage(run_id, "reduce_input")
    mapped = snapshot["mapped_evidence"]
    claims = synthesis.prepare_reduce_claims(mapped)
    assert len(claims) == count
    ids = [c["claim_id"] for c in claims]
    responses = []
    if retry:
        assert "Claude" in claims[53]["claim"] and "GPT" in claims[53]["claim"]
        responses.append(reply(ReduceFindings(excluded_claim_ids=ids)))
    else:
        assert all(c["source_type"] == "pdf_chunk" for c in claims)
    valid = ReduceFindings(groups=[ClaimGroup(theme=c["theme"], primary_claim_id=c["claim_id"])
                                   for c in claims])
    chain, inputs = install_chain(monkeypatch, responses + [reply(valid)])
    result = synthesis.reduce_claims(mapped, [], snapshot["research_brief"])
    assert chain.invoke.call_count == len(responses) + 1
    assert inputs[0]["mapped_claims"] == inputs[-1]["mapped_claims"]
    assert result["mapped_claims"] == claims
    assert result["reduce_findings"] == valid.model_dump()


def test_complete_accounting_and_original_provenance(monkeypatch, evidence):
    original = copy.deepcopy(evidence)
    findings = ReduceFindings(groups=[group("C001", conflicts=["C003"]), group("C002")])
    chain, inputs = install_chain(monkeypatch, [reply(findings)])
    result = synthesis.reduce_claims(evidence, ["derived-graph"], "Compare retention")
    assert evidence == original
    assert [c["claim_id"] for c in result["mapped_claims"]] == ["C001", "C002", "C003"]
    assert result["mapped_claims"][0]["source_id"] == "original-database-id"
    assert result["mapped_claims"][0]["metadata"] == evidence[0]["metadata"]
    assert inputs[0]["claim_count"] == 3  # Entity graph adds no independent claim.
    assert json.loads(inputs[0]["expected_claim_ids"]) == ["C001", "C002", "C003"]
    assert result["reduce_findings"] == findings.model_dump()
    assert chain.invoke.call_count == 1


@pytest.mark.parametrize("findings,key,expected", [
    (ReduceFindings(groups=[group("C001")]), "missing_claim_ids", ["C002", "C003"]),
    (ReduceFindings(groups=[group("C001", ["C002", "C003", "X999"])]), "invalid_claim_ids", ["X999"]),
    (ReduceFindings(groups=[group("C001", ["C002", "C003"])], excluded_claim_ids=["C002"]), "duplicate_assignments", {"C002": 2}),
    (ReduceFindings(groups=[group("C001", ["C002", "C002", "C003"])]), "duplicate_assignments", {"C002": 2}),
])
def test_invalid_accounting_is_repaired_with_feedback(monkeypatch, evidence, findings, key, expected):
    fixed = ReduceFindings(groups=[group("C001"), group("C002"), group("C003")])
    chain, inputs = install_chain(monkeypatch, [reply(findings), reply(fixed)])
    result = synthesis.reduce_claims(evidence, [], "Compare retention")
    feedback = json.loads(inputs[1]["validation_feedback"])
    assert feedback["errors"][key] == expected
    assert feedback["previous_output"] == findings.model_dump()
    assert inputs[1]["mapped_claims"] == inputs[0]["mapped_claims"]
    assert result["reduce_findings"] == fixed.model_dump()
    assert chain.invoke.call_count == 2


def test_retry_exhaustion_never_discards_or_excludes_claims(monkeypatch, evidence):
    incomplete = ReduceFindings(groups=[group("C001")])
    chain, _ = install_chain(monkeypatch, [reply(incomplete)])
    with pytest.raises(ValueError, match="after 3 attempts.*C002.*C003"):
        synthesis.reduce_claims(evidence, [], "Compare retention")
    assert chain.invoke.call_count == synthesis.MAX_REDUCE_ATTEMPTS == 3
    assert incomplete.excluded_claim_ids == []


def test_standalone_duplicate_conflict_and_exclusion_partition():
    findings = ReduceFindings(groups=[group("C001", ["C002"], ["C003"]), group("C004")],
                              excluded_claim_ids=["C005"])
    assert not any(synthesis.validate_reduce_accounting(findings, [f"C{i:03d}" for i in range(1, 6)]).values())
    assert findings.groups[1].duplicate_claim_ids == []
    assert findings.groups[0].conflict_details


@pytest.mark.parametrize("bad", [reply(None, parsing_error=ValueError("invalid JSON")),
    reply(ReduceFindings(groups=[group("C001"), group("C002"), group("C003")]), "length")])
def test_parse_or_truncation_failure_is_bounded(monkeypatch, evidence, bad):
    chain, _ = install_chain(monkeypatch, [bad])
    with pytest.raises(ValueError, match="after 3 attempts"):
        synthesis.reduce_claims(evidence, [], "Compare retention")
    assert chain.invoke.call_count == 3


def test_reduce_configuration_preserves_json_mode_and_raw_metadata(monkeypatch):
    from langchain_core.runnables import RunnableLambda
    model = Mock()
    model.model_copy.return_value = model
    model.with_structured_output.return_value = RunnableLambda(lambda value: value)
    monkeypatch.setattr(synthesis, "llm", model)
    synthesis.create_reduce_chain()
    model.model_copy.assert_called_once_with(update={"max_tokens": 16384})
    model.with_structured_output.assert_called_once_with(ReduceFindings, method="json_mode", include_raw=True)


def test_provider_errors_are_not_retried_as_claim_repairs(monkeypatch, evidence):
    chain, _ = install_chain(monkeypatch, [])
    chain.invoke.side_effect = RuntimeError("provider unavailable")
    with pytest.raises(RuntimeError, match="provider unavailable"):
        synthesis.reduce_claims(evidence, [], "Compare retention")
    assert chain.invoke.call_count == 1
