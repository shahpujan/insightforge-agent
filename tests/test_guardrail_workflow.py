"""Offline guardrail routing using the production graph and fake model responses."""
import asyncio
import importlib
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock
from uuid import uuid4

import pytest
from langgraph.errors import NodeCancelledError
from langgraph.graph import StateGraph

import research_store


@pytest.fixture
def app(monkeypatch, tmp_path):
    for name in ("workflow", "api", "scheduler", "guardrail_service"):
        monkeypatch.setitem(sys.modules, name, None)
        sys.modules.pop(name)
    for name in ("source_resolver", "deep_agent", "fact_checker_agent", "watchlist_store",
                 "nemoguardrails", "nemoguardrails.rails.llm.options"):
        monkeypatch.setitem(sys.modules, name, Mock(ResearchSubTask=dict))
    monkeypatch.setattr("langchain_groq.ChatGroq", Mock())
    service = importlib.import_module("guardrail_service")
    passed = SimpleNamespace(status=service.RailStatus.PASSED)
    check = AsyncMock(return_value=passed)
    service.rails.check_async = check

    # Substitute agent outputs at graph construction, retaining real routes and publication.
    outputs = {
        "planner": {"needs_clarification": False, "sub_tasks": []},
        "researcher": {"status": "RESEARCH_COMPLETED", "source_ids": ["web"], "research_results": []},
        "synthesis": {"status": "SYNTHESIS_COMPLETED", "synthesis_metadata": {}},
        "writer": {"status": "WRITER_COMPLETED", "writer_output": {"draft": "Draft"}},
        "fact_checker": {"status": "FACT_CHECK_COMPLETED", "report": "# Checked",
                         "fact_checker_output": {"markdown_report": "# Checked"}, "verification_summary": {}},
    }
    calls = []
    add = StateGraph.add_node

    def register(builder, name, action, *args, **kwargs):
        def recorded(state):
            calls.append(name)
            return outputs[name]
        return add(builder, name, recorded if name in outputs else action, *args, **kwargs)

    monkeypatch.setattr(StateGraph, "add_node", register)
    w = importlib.import_module("workflow")
    monkeypatch.setattr(w, "__file__", str(tmp_path / "workflow.py"))
    monkeypatch.setattr(w, "create_research_run", Mock(return_value=str(uuid4())))
    monkeypatch.setattr(w, "update_research_run_status", Mock())
    api = importlib.import_module("api")
    monkeypatch.setattr(api, "fail_unfinished_research_run", Mock())
    return SimpleNamespace(w=w, api=api, check=check, calls=calls, outputs=outputs,
                           passed=passed, blocked=SimpleNamespace(status=service.RailStatus.BLOCKED),
                           root=tmp_path, run_id=str(uuid4()))


def run(app, brief="Market trends"):
    result = asyncio.run(app.api.execute_research(app.run_id, brief))
    app.api.fail_unfinished_research_run.assert_not_called()
    return result


def test_partial_report_still_checked_and_published(app):
    app.outputs["researcher"].update(status="RESEARCH_PARTIAL",
        research_results=[{"task_id": "T1", "success": False}, {"task_id": "T2", "success": True}])
    app.outputs["synthesis"].update(status="SYNTHESIS_PARTIAL", synthesis_metadata={"failed_task_ids": ["T1"]})
    app.outputs["fact_checker"]["report"] = "# Checked partial report"
    result = run(app)
    assert result["status"] == "COMPLETE" and app.calls == list(app.outputs)
    assert app.check.await_args.kwargs["messages"][0]["content"] == "# Checked partial report"
    saved = app.root / "data" / "reports" / f"{app.run_id}.json"
    assert "# Checked partial report" in saved.read_text()


def test_allowed(app):
    result = run(app)
    assert result["status"] == "COMPLETE" and app.calls == list(app.outputs)
    assert [call.kwargs["messages"] for call in app.check.await_args_list] == [
        [{"role": "user", "content": "Market trends"}],
        [{"role": "assistant", "content": "# Checked"}],
    ]
    assert (app.root / "data" / "reports" / f"{app.run_id}.json").exists()


@pytest.mark.parametrize("stage", ["INPUT", "OUTPUT"])
@pytest.mark.parametrize("failure", ["POLICY", "GUARDRAIL"])
def test_rejection_and_service_error(app, stage, failure, monkeypatch):
    outcome = app.blocked if failure == "POLICY" else RuntimeError("private details")
    app.check.side_effect = ([app.passed] if stage == "OUTPUT" else []) + [outcome]
    result = run(app)
    status = f"{stage}_{failure}_FAILED"
    assert result["status"] == status
    assert app.calls == ([] if stage == "INPUT" else list(app.outputs))
    app.w.update_research_run_status.assert_called_once_with(app.run_id, status)
    assert not (app.root / "data").exists()
    assert not any(result.get(key) for key in ("report", "report_path", "writer_output", "fact_checker_output"))

    engine = MagicMock()
    monkeypatch.setattr(research_store, "engine", engine)
    execute = engine.connect.return_value.__enter__.return_value.execute
    execute.return_value.mappings.return_value.first.return_value = {"status": status}

    async def stream():
        request = Mock(is_disconnected=AsyncMock(side_effect=[False, True]))
        response = await app.api.research_status(app.run_id, request)
        return [event async for event in response.body_iterator]

    events = asyncio.run(stream())
    assert len(events) == 1 and research_store.GUARDRAIL_ERRORS[status] in events[0]
    assert "private details" not in events[0]
    execute.assert_called_once()


def test_sensitive_content_stays_local(app, monkeypatch):
    monkeypatch.setenv("TEST_API_KEY", "dummy-private-value")
    assert run(app, "Use dummy-private-value")["status"] == "INPUT_POLICY_FAILED"
    assert run(app, "student_id: 123456")["status"] == "INPUT_POLICY_FAILED"
    app.check.assert_not_awaited()
    app.outputs["fact_checker"]["report"] = "The database password is DummyValue."
    assert run(app)["status"] == "OUTPUT_POLICY_FAILED"
    app.check.assert_awaited_once()
    assert not (app.root / "data").exists()


def test_cancelled_check_stops_the_run(app):
    app.check.side_effect = asyncio.CancelledError()
    with pytest.raises(NodeCancelledError) as error:
        asyncio.run(app.w.workflow.ainvoke({"run_id": app.run_id, "research_brief": "Demand"}))
    assert isinstance(error.value.__cause__, asyncio.CancelledError)
    app.w.update_research_run_status.assert_called_once_with(app.run_id, "INPUT_GUARDRAIL_FAILED")
    assert not app.calls


@pytest.mark.parametrize("status", ["CLARIFICATION_REQUIRED", "RESEARCH_FAILED"])
def test_existing_early_exit(app, status):
    if status == "CLARIFICATION_REQUIRED":
        app.outputs["planner"].update(needs_clarification=True, clarification_question="Which market?")
    else:
        app.outputs["researcher"].update(status=status, source_ids=[])
    assert run(app)["status"] == status
    app.check.assert_awaited_once()
    assert "synthesis" not in app.calls


@pytest.mark.parametrize("stage", ["INPUT", "OUTPUT"])
def test_scheduler_preserves_baseline(app, stage):
    scheduler = importlib.import_module("scheduler")
    scheduler.get_watchlist_item.return_value = {"topic": "Demand", "is_active": True}
    scheduler.claim_execution.return_value = "claim"
    app.check.side_effect = ([app.passed] if stage == "OUTPUT" else []) + [app.blocked]
    asyncio.run(scheduler.run_watchlist_item("watch"))
    assert app.w.update_research_run_status.call_args.args[1] == f"{stage}_POLICY_FAILED"
    scheduler.finish_execution.assert_called_once_with("watch", "claim")
    scheduler.release_execution.assert_called_once_with("watch", "claim")
    assert not (app.root / "data").exists()
