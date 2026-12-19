"""Offline source-selection regression tests. No live agents or stores."""
import asyncio
import json
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from pydantic import ValidationError

import api
import document_tools
import entity_tools
import entity_store
import fact_checker_agent as checker
import research_store
import source_resolver
import web_tools
import workflow
from source_policy import DERIVED_EVIDENCE, source_scope, require_source
from student_analytics import sql_tools, sql_retriever


@pytest.mark.parametrize("options", [
    {"selected_sources": []},
    {"selected_sources": ["entity_extraction"]},
    {"selected_sources": ["uploaded_pdf"]},
    {"selected_sources": ["prior_report"]},
    {"selected_sources": ["web_search"], "document_ids": [str(uuid4())]},
    {"prior_report_ids": [str(uuid4())]},
])
def test_invalid_selection(options):
    with pytest.raises(ValidationError):
        api.ResearchRequest(research_brief="EVs", **options)


def test_submission_and_legacy_request(monkeypatch):
    invoke = AsyncMock(return_value={"status": "COMPLETE"})
    monkeypatch.setattr(api, "workflow", Mock(ainvoke=invoke))
    monkeypatch.setattr(api, "create_research_run", lambda brief: str(uuid4()))
    monkeypatch.setattr(api, "read_source", Mock(return_value={"status": "success"}))
    options = {"selected_sources": ["uploaded_pdf", "prior_report", "database", "web_search"],
               "document_ids": [str(uuid4())], "prior_report_ids": [str(uuid4())]}
    with TestClient(api.app) as client:
        for selections in (options, {}):
            response = client.post("/research/run", json={"research_brief": "EVs", **selections})
            assert response.status_code == 202
            state = invoke.await_args.args[0]
            assert state.get("selected_sources") == selections.get("selected_sources")
            assert all(state[key] == value for key, value in selections.items())


def test_disabled_task_requests_clarification_and_cannot_dispatch(monkeypatch):
    tasks = [{"id": str(i), "query": "EVs", "priority": i, "source_type": "database",
              "time_horizon": "2025"} for i in range(1, 4)]
    state = {"selected_sources": ["web_search"], "research_brief": "EVs", "run_id": "test"}
    planner = Mock(return_value={"structured_response": {"sub_tasks": tasks,
                   "needs_clarification": False, "clarification_question": ""},
                   "todos": [{"status": "pending"} for _ in tasks]})
    monkeypatch.setattr(workflow, "_invoke_planner_with_retry", planner)
    monkeypatch.setattr(workflow, "update_research_run_status", Mock())
    monkeypatch.setattr(workflow, "save_research_tasks", Mock())
    assert workflow.planner_node(state)["status"] == "CLARIFICATION_REQUIRED"
    assert "Enabled sources: web_search" in planner.call_args.args[0]["messages"][0].content
    workflow.save_research_tasks.assert_not_called()
    dispatch = AsyncMock()
    monkeypatch.setattr(workflow, "run_research_task", dispatch)
    with pytest.raises(ValueError, match="unavailable"):
        asyncio.run(workflow.researcher_node({"selected_sources": ["web_search"], "sub_tasks": tasks}))
    dispatch.assert_not_awaited()


def test_alternative_tools_blocked_before_io():
    with source_scope(DERIVED_EVIDENCE, ["allowed"]):
        for tool, args in [
            (web_tools.search_web, {"query": "EVs"}),
            (web_tools.fetch_article, {"url": "https://example.invalid"}),
            (sql_tools.get_database_schema, {}),
            (sql_tools.execute_sql, {"query": "SELECT 1"}),
            (sql_retriever.retrieve_sql_context, {"question": "EVs"}),
            (document_tools.search_documents, {"query": "EVs"}),
        ]:
            with pytest.raises(PermissionError):
                asyncio.run(tool.ainvoke(args))
    assert require_source("web_search") is None


@pytest.mark.parametrize("sources", [
    ["web_search"], ["uploaded_pdf"], ["web_search", "uploaded_pdf", "database"], None,
])
def test_derived_evidence_scope(sources, monkeypatch, tmp_path):
    receipts = {"web_search": ("a" * 32, "web"), "uploaded_pdf": ("b" * 16, "pdf_chunk"),
                "database": ("c" * 32, "database")}
    selected = sources or ["web_search"]
    evidence = {receipts[k][0]: receipts[k][1] for k in selected}
    resolve = Mock(side_effect=lambda sid: {"status": "success", "source_type": evidence[sid],
                                           "content": "Saved evidence"})
    index = Mock(return_value={"status": "success"})
    monkeypatch.setattr(entity_tools, "resolve_source", resolve)
    monkeypatch.setattr(entity_tools, "ENTITY_DIR", tmp_path)
    monkeypatch.setattr(entity_store, "store_entities", index)

    async def task_result(task, run_id):
        kind = task["source_type"]
        if kind != "entity_extraction":
            failed = task["id"] == "failed"
            return {"task_id": task["id"], "agent": workflow.SOURCE_AGENT_MAP[kind], "success": not failed,
                    "source_ids": ["failed-id" if failed else receipts[kind][0]]}

        assert task["source_ids"] == list(evidence)
        # A rejected call must not touch storage or stop subsequent valid calls.
        for sid in ("failed-id", "previous-run", "injected"):
            assert (await entity_tools.read_source.ainvoke({"source_id": sid}))["status"] == "error"
            denied = await entity_tools.save_entity_graph.ainvoke(
                {"source_id": sid, "entities": [], "relationships": []})
            assert denied["status"] == "error"
        resolve.assert_not_called()
        index.assert_not_called()
        assert not list(tmp_path.iterdir())
        graphs = []
        for sid, kind in evidence.items():
            source = await entity_tools.read_source.ainvoke({"source_id": sid})
            assert source["source_type"] == kind
            saved = await entity_tools.save_entity_graph.ainvoke(
                {"source_id": sid, "entities": [{"name": "BYD"}], "relationships": []})
            assert saved["status"] == "saved"
            graph = saved["graph_id"]
            assert json.loads((tmp_path / f"{graph}.json").read_text())["source_id"] == sid
            assert index.call_args.args[0] == sid and index.call_args.kwargs["graph_id"] == graph
            graphs.append(graph)
        return {"task_id": task["id"], "agent": "entity_extractor_agent", "success": True, "source_ids": graphs}

    monkeypatch.setattr(workflow, "run_research_task", task_result)
    tasks = [{"id": kind, "source_type": kind} for kind in selected]
    tasks += [{"id": "failed", "source_type": selected[0]},
              {"id": "extract", "source_type": "entity_extraction", "source_ids": ["injected"]}]
    state = {"sub_tasks": tasks, "source_ids": ["previous-run"], "document_ids": ["doc"]}
    if sources:
        state["selected_sources"] = sources
    result = asyncio.run(workflow.researcher_node(state))
    assert result["research_results"][-1]["success"]
    assert index.call_count == len(evidence)


def test_document_isolation(monkeypatch):
    store = Mock()
    store.similarity_search_with_score.return_value = [
        (Document(page_content="EV", metadata={"document_id": name, "chunk_id": name}), 1)
        for name in ("other", "chosen")
    ]
    monkeypatch.setattr(document_tools, "get_retrieval_components", lambda: (None, store, None))
    with source_scope("uploaded_pdf", ["chosen"]):
        result = asyncio.run(document_tools.search_documents.ainvoke({"query": "EVs"}))
    condition = store.similarity_search_with_score.call_args.kwargs["filter"].must[0]
    assert condition.key == "metadata.document_id" and condition.match.any == ["chosen"]
    assert [c["chunk_id"] for c in result["chunks"]] == ["chosen"]


def test_concurrent_scopes_are_isolated():
    async def check(doc):
        with source_scope("uploaded_pdf", [doc]):
            await asyncio.sleep(0)
            assert await asyncio.to_thread(require_source, "uploaded_pdf") == (doc,)

    async def run():
        await asyncio.gather(check("a"), check("b"))

    asyncio.run(run())


def test_sql_cannot_retrieve_workflow_data(monkeypatch):
    monkeypatch.setattr(sql_tools, "get_engine", Mock())
    with source_scope("database"):
        result = sql_tools.execute_sql.invoke({"query": "SELECT * FROM insightforge.research_runs"})
    assert "university tables" in result
    sql_tools.get_engine.assert_not_called()


def test_prior_report_and_derived_scope(tmp_path, monkeypatch):
    rid = str(uuid4())
    sid = "report_" + rid
    monkeypatch.setattr(source_resolver, "REPORT_DIR", tmp_path)
    status = Mock(return_value={"status": "FAILED"})
    monkeypatch.setattr(research_store, "get_research_status", status)
    (tmp_path / f"{rid}.json").write_text(json.dumps({
        "run_id": rid, "research_brief": "EVs", "markdown_report": "Saved findings",
        "source_ids": ["original"]}))
    assert source_resolver.read_source(sid)["status"] == "not_found"
    status.return_value = {"status": "COMPLETE"}
    source = source_resolver.read_source(sid)
    assert source["content"] == "Saved findings"
    assert source["metadata"]["underlying_source_ids"] == ["original"]

    original = workflow.execute_research_task

    async def execute(task):
        if task["source_type"] == "entity_extraction":
            assert require_source(DERIVED_EVIDENCE, sid) == (sid,)
            assert task["source_ids"] == [sid]
            return {"agent": "entity_extractor_agent", "delegation_verified": True, "source_ids": ["graph"]}
        return await original(task)

    monkeypatch.setattr(workflow, "execute_research_task", execute)
    result = asyncio.run(workflow.researcher_node({
        "selected_sources": ["prior_report"], "prior_report_ids": [rid],
        "sub_tasks": [{"id": "T1", "source_type": "prior_report"},
                      {"id": "T2", "source_type": "entity_extraction"}]}))
    assert result["source_ids"] == [sid, "graph"]
    assert result["status"] == "RESEARCH_COMPLETED"


def test_fact_checker_uses_stored_content(monkeypatch):
    monkeypatch.setattr(checker, "read_source", Mock(return_value={
        "status": "success", "source_type": "web", "content": "Saved text"}))
    monkeypatch.setattr(checker, "refetch_article", Mock())

    def verify(**kwargs):
        assert checker.retrieve_original_source("saved")["content"] == "Saved text"
        return Mock(model_dump=Mock(return_value={"verification_summary": {"pass_rate": 100},
                                                  "markdown_report": "Results"}))

    monkeypatch.setattr(workflow, "fact_check_report", verify)
    result = asyncio.run(workflow.fact_checker_node({
        "selected_sources": ["uploaded_pdf"], "source_ids": ["saved"], "writer_output": {}}))
    checker.refetch_article.assert_not_called()
    assert "stored evidence only" in result["report"]
