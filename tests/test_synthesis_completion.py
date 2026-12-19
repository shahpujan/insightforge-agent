"""Focused offline checks for final Synthesis business rules and graph handoff."""

import asyncio
from unittest.mock import AsyncMock, Mock

import pytest

import synthesis_agent as synthesis
from synthesis_schema import EvidenceBundle


def claim(number, score=None, published=None, **metadata):
    return {"claim_id": f"C{number:03d}", "source_id": f"source-{number}", "source_type": "web",
            "entity": "University", "claim": "Retention was 82%", "theme": "Retention",
            "evidence_excerpt": f"Original supporting passage {number}", "claim_date": "2025",
            "relevance_score": .8, "metadata": {"url": f"https://publisher{number}.example/report",
                "credibility_score": score, "published_date": published, **metadata}}


def reduced(claims, conflicts=(), graphs=()):
    return {"mapped_claims": claims, "entity_graphs": list(graphs),
            "reduce_findings": {"groups": [{"theme": "Retention", "primary_claim_id": claims[0]["claim_id"],
                "duplicate_claim_ids": [c["claim_id"] for c in claims[1:] if c["claim_id"] not in conflicts],
                "conflicting_claim_ids": list(conflicts), "conflict_details": "Different reported values" if conflicts else None}],
                "excluded_claim_ids": []}}


def test_confidence_requires_verified_independence_and_conflict_wins():
    claims = [claim(1, .8), claim(2, .8)]
    assert synthesis.count_independent_sources(claims) == 0
    assert synthesis.evidence_confidence(claims) == "MEDIUM"
    for i, item in enumerate(claims):
        item["metadata"].update(independence_verified=True, independent_origin_id=f"study-{i}")
    assert synthesis.count_independent_sources(claims) == 2
    assert synthesis.evidence_confidence(claims) == "HIGH"
    assert synthesis.evidence_confidence(claims, conflict=True) == "LOW"
    assert synthesis.evidence_confidence([claim(3)]) == "LOW"
    assert synthesis.evidence_confidence([claim(3, .74)]) == "LOW"
    assert synthesis.evidence_confidence([claim(3, .74)], credibility_threshold=.7) == "MEDIUM"


@pytest.mark.parametrize("shared", ["url", "pdf", "origin", "excerpt", "graph"])
def test_repeated_evidence_is_not_independent(shared):
    claims = [claim(i, independence_verified=True, independent_origin_id=f"study-{i}") for i in (1, 2)]
    if shared == "url":
        claims[0]["metadata"]["url"] = "https://www.example.org/report/?utm_source=test"
        claims[1]["metadata"]["url"] = "http://example.org/report#section"
    elif shared == "pdf":
        for item in claims:
            item["source_type"] = "pdf_chunk"
            item["metadata"]["source"] = "same-report.pdf"
    elif shared == "origin":
        for item in claims:
            item["metadata"]["underlying_source_id"] = "shared-dataset"
    elif shared == "excerpt":
        claims[1]["evidence_excerpt"] = claims[0]["evidence_excerpt"]
    else:
        claims[1]["source_type"] = "entity_graph"
    assert synthesis.count_independent_sources(claims) == 1


def test_graph_conflicts_reuse_existing_detector():
    claims = [claim(1, .99), claim(2, .99)]
    graphs = [{"graph_id": f"graph-{i}", "original_source_id": f"source-{i}", "content": {"claims": [{
        "subject": "University", "attribute": "retention", "year": 2025, "unit": "%",
        "scope": "first year", "qualifier": "exact", "value": value}]}} for i, value in ((1, 82), (2, 75))]
    processed = synthesis.process_evidence_groups(reduced(claims, graphs=graphs))
    bundle = synthesis.build_evidence_bundle(processed)
    item = bundle.sections[0].evidence[0]
    assert item.conflict and item.confidence == "LOW"
    assert "Potential source-level" in item.conflict_details
    assert "source-2" in item.conflicting_source_ids


def test_ranking_missing_last_and_section_confidence():
    items = []
    for item in [claim(1, .99), claim(2, .5, "2025-01-01"), claim(3, .9, "2025-01-01"),
                 claim(4, None, "2025-01-01"), claim(5, .1, "2026-01-01")]:
        item["metadata"]["retrieved_at"] = "2099-01-01"
        items.extend(synthesis.process_evidence_groups(reduced([item])))
    bundle = synthesis.build_evidence_bundle(items)
    assert [e.primary_source_id for e in bundle.sections[0].evidence] == ["source-5", "source-3", "source-2", "source-4", "source-1"]
    assert bundle.sections[0].confidence == "LOW"
    assert EvidenceBundle.model_validate_json(synthesis.serialize_bundle(bundle)) == bundle


def test_final_bundle_preserves_support_and_conflict_provenance():
    claims = [claim(1, .95, "2026-01-01"), claim(2, .8, "2025-01-01"), claim(3, .7)]
    result = synthesis.build_evidence_bundle(synthesis.process_evidence_groups(reduced(claims, conflicts=["C003"])))
    item = result.sections[0].evidence[0]
    assert item.primary_source_id == "source-1"
    assert item.supporting_source_ids == ["source-2"] and item.conflicting_source_ids == ["source-3"]
    assert item.source_evidence[0].evidence_excerpt == claims[1]["evidence_excerpt"]
    assert item.source_evidence[0].published_date == "2025-01-01"
    assert item.confidence == "LOW" and item.claim_date == "2025"


def test_budget_omits_intact_low_priority_items_and_protects_conflicts(monkeypatch):
    low = synthesis.process_evidence_groups(reduced([claim(1, .1)]))
    protected = synthesis.process_evidence_groups(reduced([claim(2, .9), claim(3, .9)], conflicts=["C003"]))
    bundle = synthesis.build_evidence_bundle(low + protected)
    original = bundle.model_dump()
    counter = lambda value: sum(len(s.evidence) for s in value.sections) * 100
    summarizer = Mock(side_effect=lambda value, brief, budget: (value, []))
    monkeypatch.setattr(synthesis, "summarize_bundle", summarizer)
    kept, audit = synthesis.enforce_token_budget(bundle, 100, counter)
    assert audit["original_tokens"] == 200 and audit["final_tokens"] == 100
    assert audit["omitted"][0]["primary_source_id"] == "source-1"
    assert kept.sections[0].evidence[0].conflict
    assert bundle.model_dump() == original
    assert synthesis.enforce_token_budget(bundle, 200, counter)[1]["omitted"] == []
    assert summarizer.call_count == 1  # Under-budget invocation makes no model call.
    with pytest.raises(ValueError, match="cannot fit"):
        synthesis.enforce_token_budget(kept, 50, counter)


def test_over_budget_summarizes_before_omitting(monkeypatch):
    item = claim(1)
    item["claim"] = "The retention rate for this institution in 2025 was reported as 82%."
    bundle = synthesis.build_evidence_bundle(synthesis.process_evidence_groups(reduced([item])))
    shorter = bundle.model_copy(deep=True)
    shorter.sections[0].evidence[0].claim = "Retention in 2025 was 82%."
    chain = Mock(invoke=Mock(return_value={"parsed": shorter, "raw": None, "parsing_error": None}))
    monkeypatch.setattr(synthesis, "create_bundle_summary_chain", lambda: chain)
    # New: count the actual serialized Writer bundle with the installed tiktoken.
    budget = synthesis.count_bundle_tokens(shorter)
    output, audit = synthesis.enforce_token_budget(bundle, budget, research_brief="Retention")
    assert output == shorter and audit["omitted"] == []
    assert audit["original_tokens"] > audit["final_tokens"] == budget
    assert audit["summarization_status"] == "accepted"
    assert output.sections[0].evidence[0].evidence_excerpt == item["evidence_excerpt"]
    chain.invoke.assert_called_once()


@pytest.mark.parametrize("field,value", [("primary_source_id", "invented"), ("evidence_excerpt", "edited"),
    ("confidence", "HIGH"), ("credibility_score", .99), ("conflict", True), ("claim", "Retention was 99%"),
    ("claim", "Retention was −82%"), ("claim", "Retention was 82%; withdrawals were 82%")])
def test_summary_cannot_change_protected_fields_or_numbers(monkeypatch, field, value):
    bundle = synthesis.build_evidence_bundle(synthesis.process_evidence_groups(reduced([claim(1)])))
    modified = bundle.model_copy(deep=True)
    setattr(modified.sections[0].evidence[0], field, value)
    chain = Mock(invoke=Mock(return_value={"parsed": modified, "raw": None, "parsing_error": None}))
    monkeypatch.setattr(synthesis, "create_bundle_summary_chain", lambda: chain)
    with pytest.raises(ValueError, match="Summarization changed"):
        synthesis.summarize_bundle(bundle, "Brief", 50)


def test_summary_failure_uses_bounded_fallback(monkeypatch):
    bundle = synthesis.build_evidence_bundle(synthesis.process_evidence_groups(reduced([claim(1)])) +
                                             synthesis.process_evidence_groups(reduced([claim(2)])))
    summarizer = Mock(side_effect=ValueError("Invalid structured summary"))
    monkeypatch.setattr(synthesis, "summarize_bundle", summarizer)
    output, audit = synthesis.enforce_token_budget(bundle, 100,
        lambda value: sum(len(s.evidence) for s in value.sections) * 100)
    assert audit["summarization_status"] == "rejected_or_failed"
    assert "Invalid structured summary" in audit["summarization_error"]
    assert len(audit["omitted"]) == 1 and audit["final_tokens"] == 100
    summarizer.assert_called_once()


def test_real_model_token_budget():
    bundle = synthesis.build_evidence_bundle(synthesis.process_evidence_groups(reduced([claim(1)])))
    count = synthesis.count_bundle_tokens(bundle)
    assert count > 0
    assert synthesis.enforce_token_budget(bundle, count)[1]["final_tokens"] == count


def test_summary_chain_uses_existing_model_and_structured_bundle(monkeypatch):
    from langchain_core.runnables import RunnableLambda
    model = Mock()
    model.model_copy.return_value = model
    model.with_structured_output.return_value = RunnableLambda(lambda value: value)
    monkeypatch.setattr(synthesis, "llm", model)
    synthesis.create_bundle_summary_chain()
    model.model_copy.assert_called_once_with(update={"max_tokens": 16384})
    model.with_structured_output.assert_called_once_with(EvidenceBundle, method="json_mode", include_raw=True)


def test_dynamic_researcher_to_synthesis_handoff(monkeypatch):
    import workflow
    from langgraph.graph import START, END
    update = Mock()
    result = {"evidence_bundle": {"sections": []}, "entity_graph_ids": ["graph-current"],
              "synthesis_metadata": {"failed_sources": []}}
    runner = AsyncMock(return_value=result)
    monkeypatch.setattr(synthesis, "synthesize_sources", runner)
    monkeypatch.setattr(workflow, "update_research_run_status", update)
    output = asyncio.run(workflow.synthesis_node({"run_id": "current-run", "status": "RESEARCH_COMPLETED",
        "research_brief": "Brief", "source_ids": ["pdf-current", "web-current", "graph-current"]}))
    assert runner.call_args.args == (["pdf-current", "web-current", "graph-current"], "Brief")
    assert runner.call_args.kwargs["research_tasks"] == []
    assert runner.call_args.kwargs["research_results"] == []
    assert output["status"] == "SYNTHESIS_COMPLETED" and output["evidence_bundle"] == result["evidence_bundle"]
    assert [call.args[1] for call in update.call_args_list] == ["SYNTHESIZING", "SYNTHESIS_COMPLETED"]
    edges = workflow.workflow.get_graph().edges
    assert any(e.source == "researcher" and e.target == "synthesis" for e in edges)
    # Synthesis now hands off to Writer. Require the whole route without shortcuts.
    for source, target in [("synthesis", "writer"), ("writer", "fact_checker"),
                           ("fact_checker", "output_guardrail"), ("complete", END)]:
        assert {edge.target for edge in edges if edge.source == source} == {target}
    # Only the output guardrail may allow publication or stop the checked report.
    assert {edge.target for edge in edges if edge.source == "output_guardrail"} == {"complete", END}


def test_partial_handoff_records_only_failed_ids(monkeypatch):
    import workflow
    monkeypatch.setattr(synthesis, "synthesize_sources", AsyncMock(return_value={
        "synthesis_metadata": {"failed_sources": []}}))
    output = asyncio.run(workflow.synthesis_node({"research_brief": "Compare", "source_ids": ["web"],
        "research_results": [{"task_id": "T1", "success": False, "error": "private"},
                             {"task_id": "T2", "success": True}]}))
    assert output["status"] == "SYNTHESIS_PARTIAL"
    assert output["synthesis_metadata"] == {"failed_sources": [], "failed_task_ids": ["T1"]}


def test_synthesis_failure_updates_run(monkeypatch):
    import workflow
    update = Mock()
    monkeypatch.setattr(workflow, "update_research_run_status", update)
    monkeypatch.setattr(synthesis, "synthesize_sources", AsyncMock(side_effect=ValueError("No evidence")))
    with pytest.raises(ValueError, match="No evidence"):
        asyncio.run(workflow.synthesis_node({"run_id": "run", "research_brief": "Brief", "source_ids": []}))
    assert update.call_args.args == ("run", "SYNTHESIS_FAILED")
