"""Offline extraction, reconciliation, and private replay checks."""
import asyncio
import json
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage

import entity_store
import entity_tools
import source_resolver
import stage_replay
import synthesis_agent as s
import workflow
import writer_snapshot
from source_policy import DERIVED_EVIDENCE, source_scope, require_source


@pytest.mark.parametrize("partial", [False, True])
def test_fifteen_sources_and_real_receipts(tmp_path, monkeypatch, partial):
    ids = [uuid4().hex for _ in range(15)]
    for sid in ids:
        (tmp_path / f"{sid}.json").write_text(json.dumps({"source_id": sid, "body_text": "BYD in Europe"}))
    monkeypatch.setattr(source_resolver, "WEB_DIR", tmp_path)
    # The resolver checks web articles before graphs. Mirror the separate production stores.
    graphs_dir = tmp_path / "entities"
    graphs_dir.mkdir()
    monkeypatch.setattr(source_resolver, "GRAPH_DIR", graphs_dir)
    monkeypatch.setattr(entity_tools, "ENTITY_DIR", graphs_dir)
    index = Mock(return_value={"status": "success", "stored_count": 1})
    monkeypatch.setattr(entity_store, "store_entities", index)
    seen = []

    async def invoke(inputs, config):
        sid, = require_source(DERIVED_EVIDENCE)
        seen.append(sid)
        assert (await entity_tools.read_source.ainvoke({"source_id": sid}))["status"] == "success"
        other = ids[(ids.index(sid) + 1) % len(ids)]
        assert (await entity_tools.read_source.ainvoke({"source_id": other}))["status"] == "error"
        if not partial or sid != ids[0]:
            await entity_tools.save_entity_graph.ainvoke({
                "source_id": sid, "entities": [] if sid == ids[-1] else [{"name": "BYD"}],
                "relationships": []}, config=config)
        return {"messages": [AIMessage(content="", tool_calls=[{"name": "task", "id": "delegate",
                             "args": {"subagent_type": "entity_extractor_agent"}}])]}

    monkeypatch.setattr(workflow, "insightforge_research_executor", Mock(ainvoke=invoke))
    task = dict(id="T4", query="Extract entities", time_horizon="2025",
                source_type="entity_extraction", source_ids=ids)
    with source_scope(DERIVED_EVIDENCE, ids):
        result = asyncio.run(workflow.run_research_task(task))
        with pytest.raises(PermissionError):
            asyncio.run(workflow.extract_sources({**task, "source_ids": ["unknown"]}))
    assert sorted(seen) == sorted(ids)
    assert result["success"] and result["delegation_verified"]
    graphs = result["source_ids"]
    assert len(set(graphs)) == index.call_count == 15 - int(partial)
    assert {call.kwargs["graph_id"] for call in index.call_args_list} == set(graphs)
    assert [source_resolver.read_source(g)["metadata"]["source_id"] for g in graphs] == ids[int(partial):]
    assert any("no extracted entities" in warning for warning in result["warnings"])
    if partial:
        assert result["failed_sources"] == [{"source_id": ids[0], "reason": "T4: no graph save tool call"}]


def evidence():
    return [{"source_type": "web", "source_id": "article",
             "metadata": {"title": "Report", "large": "unused" * 200},
             "claims": [dict(entity="BYD", theme="Sales", claim=f"Sales in 2025: {i}",
                             evidence_excerpt=f"Sales in 2025: {i}", relevance_score=.9)
                        for i in range(1, 98)]}]


def reply(parsed, reason="stop"):
    return {"parsed": parsed, "raw": AIMessage(content=parsed.model_dump_json(),
            response_metadata={"finish_reason": reason})}


def incomplete():
    return s.ReduceFindings(groups=[s.ClaimGroup(primary_claim_id=f"C{i:03d}", theme="Sales")
                                    for i in range(1, 98) if i != 85])


def test_unrelated_prior_report_and_rejected_repair_keep_web_claims(monkeypatch):
    article = evidence()[0]
    article["claims"] = article["claims"][:4]
    prior = dict(source_type="prior_report", source_id="prior", metadata={"title": "AI pricing"}, claims=[])
    monkeypatch.setattr(s, "read_source", lambda sid: {"status": "success", "source_type":
                        "web" if sid == "article" else "prior_report"})
    monkeypatch.setattr(s, "process_sources_parallel", AsyncMock(return_value={
        "mapped_evidence": [article, prior], "total_claims": 4, "successful_sources": 2, "failed_sources": []}))
    groups = [s.ClaimGroup(primary_claim_id=f"C{i:03d}", theme="Sales") for i in range(1, 5)]
    chain = Mock()
    chain.invoke.side_effect = [reply(s.ReduceFindings(groups=groups[:3])), reply(s.ReduceFindings(groups=groups))]
    monkeypatch.setattr(s, "create_reduce_chain", lambda: chain)
    monkeypatch.setattr(s, "_repair_call", Mock(side_effect=[
        s._Repair(assignments=[dict(claim_id="C004", action="exclude", reason="Unrelated")]),
        s._Review(valid=False, errors=["Relevant sales claim"])]))
    result = asyncio.run(s.synthesize_sources(["article", "prior"], "BYD sales",
        research_tasks=[{"id": "T1", "source_type": "web_search", "source_ids": ["article"]},
                        {"id": "T2", "source_type": "prior_report", "source_ids": ["prior"]}]))
    assert chain.invoke.call_count == 2
    payload = chain.invoke.call_args.args[0]
    assert "AI pricing" not in payload["mapped_claims"]
    assert "Relevant sales claim" in payload["validation_feedback"]
    meta = result["synthesis_metadata"]
    assert meta["prior_report_without_findings"] and not meta["excluded_claim_ids"]
    assert meta["token_budget"]["coverage_after"]["T1"]["evidence_count"] == 4


def test_truncation_then_one_missing_of_97(monkeypatch):
    partial = incomplete()
    chain = Mock()
    chain.invoke.side_effect = [reply(partial, "length"), reply(partial, "length"), reply(partial)]
    monkeypatch.setattr(s, "create_reduce_chain", lambda: chain)
    repair = Mock(side_effect=[s._Repair(assignments=[dict(claim_id="C085", action="conflict",
                  primary_id="C001", reason="Same metric and period, incompatible sales")]),
                  s._Review(valid=True, errors=[])])
    monkeypatch.setattr(s, "_repair_call", repair)
    output = s.reduce_claims(evidence(), [], "BYD sales")
    assert chain.invoke.call_count == 3 and repair.call_count == 2
    payload = chain.invoke.call_args.args[0]
    assert "unused" not in payload["mapped_claims"]
    assert json.loads(payload["validation_feedback"])["previous_output"] is None
    assert len(repair.call_args.args[2]["missing"]) == 1
    result = s.ReduceFindings.model_validate(output["reduce_findings"])
    assert not any(s.validate_reduce_accounting(result, [f"C{i:03d}" for i in range(1, 98)]).values())
    assert result.groups[0].conflicting_claim_ids == ["C085"]
    assert result.groups[1:] == partial.groups[1:]
    assert not partial.groups[0].conflicting_claim_ids
    assert output["mapped_claims"][0]["metadata"] == evidence()[0]["metadata"]


@pytest.mark.parametrize("case", ["invalid", "duplicate", "review", "truncated", "json"])
def test_bad_recovery_fails_closed(monkeypatch, case):
    chain = Mock()
    chain.invoke.return_value = reply(incomplete())
    monkeypatch.setattr(s, "create_reduce_chain", lambda: chain)
    item = dict(claim_id="C085", primary_id="bad" if case == "invalid" else "C001",
                action="duplicate", reason="Same metric")
    patch = reply(s._Repair(assignments=[item] * (2 if case == "duplicate" else 1)),
                  "length" if case == "truncated" else "stop")
    if case == "json":
        patch["raw"].content = '{"assignments":['
    model = Mock()
    model.with_structured_output.return_value.invoke.side_effect = [
        patch, reply(s._Review(valid=False, errors=["Contradiction"]))] * s.MAX_REDUCE_ATTEMPTS
    monkeypatch.setattr(s, "_reduce_model", lambda: model)
    with pytest.raises(ValueError, match="recovery"):
        s.reduce_claims(evidence(), [], "BYD sales")
    assert chain.invoke.call_count == (s.MAX_REDUCE_ATTEMPTS if case == "review" else 1)


def test_reconcile_standalone_duplicate_and_exclusion(monkeypatch):
    grouped = incomplete()
    grouped.groups = [g for g in grouped.groups if g.primary_claim_id not in ("C086", "C087")]
    proposal = s._Repair(assignments=[
        dict(claim_id="C086", action="duplicate", primary_id="C085", reason="Same finding"),
        dict(claim_id="C085", action="standalone", reason="Distinct vehicle sales"),
        dict(claim_id="C087", action="exclude", reason="Unrelated industry")])
    monkeypatch.setattr(s, "_repair_call", Mock(side_effect=[proposal, s._Review(valid=True, errors=[])]))
    data = evidence()
    data[0]["claims"][85] = data[0]["claims"][84].copy()
    data[0]["claims"][86].update(claim="Wheat harvest", evidence_excerpt="Wheat harvest")
    result = s._recover_missing(grouped, ["C085", "C086", "C087"], s.prepare_reduce_claims(data), "EV sales")
    assert result.groups[-1].primary_claim_id == "C085"
    assert result.groups[-1].duplicate_claim_ids == ["C086"]
    assert result.excluded_claim_ids == ["C087"]
    assert grouped.excluded_claim_ids == []


def test_private_map_snapshot_before_failure(tmp_path, monkeypatch):
    rid = str(uuid4())
    monkeypatch.setattr(writer_snapshot, "ROOT", tmp_path)
    monkeypatch.setattr(s, "read_source", lambda sid: {"source_type": "web", "status": "success"})
    mapped = evidence()
    mapped[0]["metadata"]["api_key"] = "private"

    async def run_map(*args):
        return dict(mapped_evidence=mapped, total_claims=97)

    monkeypatch.setattr(s, "process_sources_parallel", run_map)
    monkeypatch.setattr(s, "reduce_claims", Mock(side_effect=ValueError("rejected")))
    with pytest.raises(ValueError, match="rejected"):
        asyncio.run(s.synthesize_sources(["article"], "Brief", run_id=rid))
    saved = stage_replay.load_stage(rid, "reduce_input")
    assert "private" not in json.dumps(saved)
    assert saved["mapped_evidence"] == evidence()
    monkeypatch.setattr(stage_replay, "load_receipts", lambda _: ("Brief", [{"id": "T1", "source_type": "web_search"}],
                                                               {"T1": {"source_ids": ["article"]}}))
    reduce = Mock(return_value={"reduce_findings": {}})
    monkeypatch.setattr(s, "reduce_claims", reduce)
    asyncio.run(stage_replay.replay("reduce", rid))
    reduce.assert_called_once_with(evidence(), [], "Brief")
