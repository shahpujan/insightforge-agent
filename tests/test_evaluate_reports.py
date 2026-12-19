"""Synthetic reports only. No production workflows, databases or model calls."""
import csv
import json
import sys
from datetime import datetime, timedelta, timezone
from unittest.mock import Mock
from uuid import uuid4

import pytest

import evaluate_reports as harness


@pytest.fixture
def sample(tmp_path, monkeypatch):
    monkeypatch.setattr(harness, "DATA", tmp_path)
    rid = str(uuid4())
    now = datetime.now(timezone.utc)
    run = dict(run_id=rid, status="COMPLETE", created_at=now, updated_at=now + timedelta(seconds=93))
    report = dict(
        run_id=rid, research_brief="Demand", source_ids=["web", "failed"],
        research_tasks=[dict(id="T1", query="Demand", source_type="web_search"),
                        dict(id="T2", query="Entities", source_type="entity_extraction")],
        research_results=[dict(task_id="T1", success=True, source_ids=["web"]),
                          dict(task_id="T2", success=False, source_ids=["failed"])],
        markdown_report="Demand rose. [UNVERIFIED] [Source: Example]",
        writer_output=dict(
            structured_report=dict(executive_summary=[dict(statement="Demand rose.", evidence_ids=["E1"])]),
            evidence_lookup={"E1": dict(primary_source_id="web", evidence_excerpt="Orders increased.",
                                         claim="Do not send the synthesized claim.")},
            writer_metadata=dict(grounding_validation="passed", token_usage=dict(
                prompt_tokens=42, completion_tokens=10))),
        verification_summary=dict(total_checked=1, passed=0, failed=1, pass_rate=0),
        fact_checker_output=dict(verification_results=[dict(statement="Demand rose.", status="UNVERIFIED")]),
        synthesis_metadata=dict(token_budget=dict(coverage_after={"T1": {"evidence_count": 1}},
                                                  omitted=[{}], final_tokens=6000, budget=6000)))
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / f"{rid}.json").write_text(json.dumps(report))
    return report, run


def test_offline_metrics(sample, monkeypatch):
    judge = Mock(side_effect=AssertionError)
    monkeypatch.setattr(harness, "judge", judge)
    row = harness.evaluate(*sample)
    judge.assert_not_called()
    assert row["duration_seconds"] == 93
    assert (row["tasks_planned"], row["tasks_completed"], row["tasks_failed"]) == (2, 1, 1)
    assert row["task_coverage_pct"] == 50 and row["synthesis_coverage_pct"] == 100
    assert row["citation_validity_pct"] == 100 and row["fact_pass_rate_pct"] == 0
    assert row["failed_claims_marked"] and not row["fact_target_met"]
    assert row["bundle_within_6000"] and row["items_omitted"] == 1
    assert row["writer_call_input_tokens"] == 42 and row["run_total_tokens"] is None
    assert row["writer_grounding"] == "passed" and row["judge_evidence_faithfulness"] is None


def test_complete_run_does_not_imply_complete_report_coverage(sample):
    report, run = sample
    report["research_tasks"][1]["source_type"] = "uploaded_pdf"
    report["synthesis_metadata"]["token_budget"]["coverage_after"]["T2"] = {"evidence_count": 0}
    report["writer_output"]["structured_report"]["sections"] = [
        dict(task_id="T1", claims=[dict(statement="Demand rose.", evidence_ids=["E1"])]),
        dict(task_id="T2", claims=[])]
    row = harness.evaluate(report, run)
    assert row["status"] == "COMPLETE"
    assert row["task_coverage_pct"] == row["synthesis_coverage_pct"] == row["report_task_coverage_pct"] == 50
    assert harness.aggregate([row])["report_task_coverage_pct"] == 50


def test_older_report_unknown_metrics_and_database_fallback(sample):
    report, run = sample
    for key in ("research_results", "synthesis_metadata", "writer_output", "verification_summary"):
        del report[key]
    row = harness.evaluate(report, {})
    for key in ("tasks_completed", "fact_pass_rate_pct", "writer_grounding", "items_omitted",
                "duration_seconds", "task_coverage_pct", "citation_validity_pct", "status"):
        assert row[key] is None
    run["tasks"] = [{"task_id": task["id"], "status": "completed"} for task in report["research_tasks"]]
    assert harness.evaluate(report, run)["task_coverage_pct"] == 100


@pytest.mark.parametrize("source", ["outside", "failed", None])
def test_missing_or_unauthorized_evidence_blocks_judge(sample, source, monkeypatch):
    report, run = sample
    lookup = report["writer_output"]["evidence_lookup"]
    if source:
        lookup["E1"]["primary_source_id"] = source
    else:
        lookup.clear()
    judge = Mock()
    monkeypatch.setattr(harness, "judge", judge)
    row = harness.evaluate(report, run, True)
    judge.assert_not_called()
    assert row["judge_status"] == "insufficient authorized evidence"
    if source != "failed":
        assert row["citation_validity_pct"] == 0


def test_mock_judge_receives_linked_excerpts_only(sample, monkeypatch):
    report, run = sample
    report["writer_output"]["evidence_lookup"]["E2"] = dict(
        primary_source_id="outside", evidence_excerpt="PRIVATE")
    judge = Mock(return_value={key: 4 for key in harness.Scores.model_fields})
    monkeypatch.setattr(harness, "judge", judge)
    row = harness.evaluate(report, run, True)
    payload = json.dumps(judge.call_args.args[0])
    assert "Orders increased." in payload and "PRIVATE" not in payload
    assert "Do not send" not in payload and "similarity_score" not in payload
    assert row["judge_evidence_faithfulness"] == 4 and row["fact_pass_rate_pct"] == 0
    judge.side_effect = RuntimeError("private")
    row = harness.evaluate(report, run, True)
    assert row["judge_status"] == "failed (RuntimeError)" and row["judge_completeness"] is None


def test_weighted_aggregate_and_unknown_values(sample):
    first = harness.evaluate(*sample)
    second = dict(first, fact_passed=4, fact_failed=0, fact_checked=4, fact_pass_rate_pct=100,
                  fact_target_met=True)
    totals = harness.aggregate([first, second])
    assert totals["fact_pass_rate_pct"] == 80 and totals["fact_target_met"]
    assert totals["mean_judge_completeness"] is None


@pytest.mark.parametrize("finish,score", [("length", 4), ("stop", 6), ("stop", 3)])
def test_judge_schema_and_truncation(sample, monkeypatch, finish, score):
    groq = Mock()
    monkeypatch.setitem(sys.modules, "langchain_groq", groq)
    chain = groq.ChatGroq.return_value.with_structured_output.return_value
    chain.invoke.return_value = {
        "raw": Mock(response_metadata={"finish_reason": finish}),
        "parsed": {k: score for k in harness.Scores.model_fields},
    }
    row = harness.evaluate(*sample, use_judge=True)
    assert row["judge_task_relevance"] == (3 if score == 3 else None)
    assert row["writer_grounding"] == "passed"
    chain.invoke.assert_called_once()


@pytest.mark.parametrize("status", ["FAILED", "WRITING", None])
def test_require_complete(sample, status, monkeypatch):
    report, _ = sample
    store = Mock()
    store.get_research_status.return_value = {"status": status} if status else None
    monkeypatch.setitem(sys.modules, "research_store", store)
    with pytest.raises(ValueError, match="incomplete"):
        harness.load_report(report["run_id"], False)


def test_cli_exports_and_deduplicates(sample, monkeypatch):
    report, _ = sample
    rid = report["run_id"]
    monkeypatch.setattr(sys, "argv", ["evaluate_reports.py", "--files-only", rid, rid])
    assert harness.main() == 0
    out = next((harness.DATA / "evaluations").iterdir())
    result = json.loads((out / "results.json").read_text())
    assert len(result["reports"]) == result["aggregate"]["reports"] == 1
    assert result["reports"][0]["status"] is None
    for name in ("reports.csv", "aggregate.csv"):
        assert len(list(csv.DictReader((out / name).read_text().splitlines()))) == 1
    assert rid in (out / "summary.md").read_text()
    assert "Orders increased." not in (out / "results.json").read_text()
