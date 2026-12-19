"""Offline budget regressions; no Planner, Researcher or model calls."""
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

import synthesis_agent as synthesis
from synthesis_schema import EvidenceBundle, EvidenceSection, RankedEvidence


def item(source, claim, excerpt, **kwargs):
    return RankedEvidence(entity="Example", claim=claim, primary_source_id=source,
                          evidence_excerpt=excerpt, confidence="LOW", **kwargs)


@pytest.fixture
def evidence():
    data = Path(__file__).resolve().parents[1] / "data"
    validation = json.loads(next(data.glob("synthesis_validation_*.json")).read_text(encoding="utf-8-sig"))
    omitted = validation["synthesis_metadata"]["token_budget"]["omitted"]
    database = next(entry for entry in omitted
                    if (data / "sql_evidence" / (entry["primary_source_id"] + ".json")).exists())
    sql = json.loads((data / "sql_evidence" / (database["primary_source_id"] + ".json")).read_text())
    # Reuse the recorded claim and exact saved SQL result, not a fresh Map run.
    db = item(database["primary_source_id"], database["claim"], json.dumps(sql["rows"]))
    saved = EvidenceBundle.model_validate_json(next(data.glob("writer_sample_evidence_bundle_*.json")).read_text())
    external = saved.sections[0].evidence[0].model_copy(deep=True)
    extra = item("supplement", "Background information", "Background passage",
                 published_date="2026-01-01", credibility_score=.99)
    bundle = EvidenceBundle(sections=[EvidenceSection(theme="Comparison", evidence=[db, external, extra], confidence="LOW")])
    tasks = [{"id": "internal", "source_type": "database", "source_ids": [db.primary_source_id]},
             {"id": "external", "source_type": "web", "source_ids": [external.primary_source_id]},
             {"id": "graphs", "source_type": "entity_extraction", "source_ids": []}]
    return bundle, tasks


def test_saved_database_and_external_findings_survive(evidence, monkeypatch, capsys):
    bundle, tasks = evidence
    original = bundle.model_dump()
    monkeypatch.setattr(synthesis, "summarize_bundle", Mock(side_effect=ValueError("offline fallback")))
    essential = synthesis.bundle_from_items([("Comparison", e) for e in bundle.sections[0].evidence[:2]])
    budget = synthesis.count_bundle_tokens(essential)
    output, audit = synthesis.enforce_token_budget(bundle, budget, research_tasks=tasks)
    assert output == essential
    assert output.sections[0].evidence[-1].credibility_score is None
    assert output.sections[0].evidence[-1].published_date is None
    assert audit["coverage_before"] == audit["coverage_after"]
    assert [e["primary_source_id"] for e in audit["omitted"]] == ["supplement"]
    assert audit["final_tokens"] <= budget
    assert bundle.model_dump() == original
    assert "coverage_before" in capsys.readouterr().out


def test_essential_overflow_reports_tasks_and_budget(evidence, monkeypatch, capsys):
    bundle, tasks = evidence
    monkeypatch.setattr(synthesis, "summarize_bundle", Mock(side_effect=ValueError("offline fallback")))
    with pytest.raises(ValueError, match="cannot fit.*budget=1.*internal.*external"):
        synthesis.enforce_token_budget(bundle, 1, research_tasks=tasks)
    assert '"coverage_after"' in capsys.readouterr().out


def test_missing_task_coverage_fails_even_under_budget(evidence):
    bundle, tasks = evidence
    tasks.append({"id": "missing", "source_ids": ["absent"]})
    with pytest.raises(ValueError, match="coverage missing.*missing"):
        synthesis.enforce_token_budget(bundle, 6000, research_tasks=tasks)


def test_essential_claims_are_not_summary_candidates(evidence, monkeypatch):
    bundle, _ = evidence
    chain = Mock(invoke=Mock(return_value={"parsed": bundle, "raw": None}))
    monkeypatch.setattr(synthesis, "create_bundle_summary_chain", lambda: chain)
    protected = {synthesis.evidence_key(e) for e in bundle.sections[0].evidence[:2]}
    synthesis.summarize_bundle(bundle, "Compare internal and external findings", 6000, protected)
    assert json.loads(chain.invoke.call_args.args[0]["eligible_positions"]) == [[0, 2]]


def test_multiple_task_findings_and_conflicts_survive(monkeypatch):
    findings = [item("inventory", "Sold 25 units", "25 units"),
                item("inventory", "Stock was 100 units", "100 units"),
                item("benchmark", "Peers sold 30 units", "30 units"),
                item("dispute", "Peers sold 20 units", "20 units", conflict=True),
                item("extra", "Background", "Background")]
    bundle = synthesis.bundle_from_items([("Sales", e) for e in findings])
    tasks = [{"id": "sales", "source_ids": ["inventory"]},
             {"id": "comparison", "source_ids": ["benchmark"]}]
    monkeypatch.setattr(synthesis, "summarize_bundle", Mock(side_effect=ValueError("offline")))
    output, audit = synthesis.enforce_token_budget(bundle, 400,
        lambda value: sum(len(s.evidence) for s in value.sections) * 100, research_tasks=tasks)
    assert {e.claim for s in output.sections for e in s.evidence} == {e.claim for e in findings[:4]}
    assert audit["coverage_after"]["sales"]["evidence_count"] == 2
