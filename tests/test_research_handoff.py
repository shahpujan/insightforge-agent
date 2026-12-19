"""Research handoff checks. Run this file for three live Groq handoffs.

pytest on this file runs only offline regression tests. --storage-only tests
real hybrid/RRF/reranker retrieval and source resolution without an LLM.
"""

from concurrent.futures import ThreadPoolExecutor
import asyncio
import json
import uuid
from unittest.mock import Mock, patch

import pytest
from langchain_core.messages import AIMessage

from workflow import execute_research_task


test_task = {
    "id": "T_PDF_TEST",
    "source_type": "uploaded_pdf",
    "query": (
        "Find student satisfaction findings in the "
        "Southern Crossbridge University annual report 2025"
    ),
    "time_horizon": "2025",
}

# Previous: result = execute_research_task(test_task) at module import time.
# That invoked Groq during pytest collection, had no assertions or owner cleanup,
# and could not demonstrate three consecutive successful executions.


def check_storage_coexistence():
    import document_tools
    import entity_store
    import source_resolver
    from qdrant_client.local.persistence import CollectionPersistence

    evidence = document_tools.search_documents.invoke({"query": test_task["query"]})
    ids = [chunk["chunk_id"] for chunk in evidence["chunks"]]
    assert ids, "Real PDF retrieval returned no evidence"
    assert document_tools.get_retrieval_components()[0] is entity_store.get_qdrant_client()
    assert source_resolver.get_qdrant_client() is entity_store.get_qdrant_client()
    # LangGraph tools may run on worker threads; verify reads across threads too.
    with ThreadPoolExecutor(max_workers=2) as pool:
        resolved = list(pool.map(source_resolver.read_source, ids))
    assert all(item["status"] == "success" and item["content"] for item in resolved)
    assert all("text" not in item for item in evidence["chunks"])
    print(f"STORAGE PASS: {len(ids)} actual chunks resolved with the retrieval client alive", flush=True)
    print(f"SQLite check_same_thread: {CollectionPersistence.CHECK_SAME_THREAD}", flush=True)


def _executor_result(ids):
    return {
        "messages": [AIMessage(content="", tool_calls=[{
            "name": "task", "args": {"subagent_type": "document_reader_agent"}, "id": "delegation-1",
        }])],
        "structured_response": {"source_ids": ids},
    }


def _fake_executor(monkeypatch, ids, *, delegated=True):
    """Exercise the real callback path without LLMs or external services."""
    import workflow
    async def invoke(inputs, config):
        assert config["recursion_limit"] == 30
        callback = config["callbacks"][0]
        run_id = uuid.uuid4()
        callback.on_tool_start({"name": "search_documents"}, "{}", run_id=run_id)
        callback.on_tool_end({"chunks": [{"chunk_id": sid} for sid in ids]}, run_id=run_id)
        return _executor_result([]) if delegated else {"messages": []}
    monkeypatch.setattr(workflow, "insightforge_research_executor", Mock(ainvoke=invoke))


def test_every_source_is_validated(monkeypatch):
    import workflow
    _fake_executor(monkeypatch, ["missing", "valid"])
    reader = Mock(side_effect=lambda source_id: {"status": "not_found" if source_id == "missing" else "success"})
    monkeypatch.setattr(workflow, "read_source", reader)
    with pytest.raises(ValueError, match="missing validation failed"):
        asyncio.run(execute_research_task(test_task))
    reader.assert_called_once_with("missing")


def test_structured_handoff_has_only_references(monkeypatch):
    import workflow
    _fake_executor(monkeypatch, ["first", "second", "first"])
    reader = Mock(return_value={"status": "success", "content": "must not enter state"})
    monkeypatch.setattr(workflow, "read_source", reader)
    result = asyncio.run(execute_research_task(test_task))
    assert result["source_ids"] == ["first", "second"]
    assert reader.call_count == 2
    assert set(result) == {"task_id", "agent", "delegation_verified", "source_ids"}


def _interrupted_executor(monkeypatch, kind, ids, specialist=None):
    import workflow
    from langgraph.errors import GraphRecursionError
    from langchain_core.tools import tool

    @tool
    def task(subagent_type: str) -> str:
        """Simulate the executor's delegation using real LangChain tool callbacks."""
        return "delegated"

    async def invoke(inputs, config):
        assert config["recursion_limit"] == 30
        await task.ainvoke({"subagent_type": specialist or workflow.SOURCE_AGENT_MAP[kind]}, config=config)
        callback = config["callbacks"][0]
        for sid in ids:
            key = uuid.uuid4()
            if kind == "uploaded_pdf":
                name, payload = "search_documents", {"chunks": [{"chunk_id": sid}]}
            else:
                name, payload = "fetch_article", {"status": "saved", "source_id": sid}
            callback.on_tool_start({"name": name}, "{}", run_id=key)
            callback.on_tool_end(payload, run_id=key)
        raise GraphRecursionError("Recursion limit reached")

    monkeypatch.setattr(workflow, "insightforge_research_executor", Mock(ainvoke=invoke))


@pytest.mark.parametrize("kind,stored,size", [("uploaded_pdf", "pdf_chunk", 16), ("web_search", "web", 32)])
def test_recursion_recovers_only_valid_receipts(monkeypatch, kind, stored, size):
    import workflow
    valid, missing, wrong = (letter * size for letter in "abc")
    _interrupted_executor(monkeypatch, kind, [missing, valid, valid, wrong])
    def resolve(sid):
        if sid == missing:
            return {"status": "not_found"}
        return dict(status="success", source_id=sid, source_type=stored if sid == valid else "database",
                    content="stored passage")
    monkeypatch.setattr(workflow, "read_source", resolve)
    updates = Mock()
    monkeypatch.setattr(workflow, "update_research_task_status", updates)
    monkeypatch.setattr(workflow, "update_research_run_status", Mock())
    state = {"run_id": "run", "selected_sources": [kind], "document_ids": ["chosen"],
             "sub_tasks": [{**test_task, "source_type": kind}], "todos": [{"status": "pending"}]}
    result = asyncio.run(workflow.researcher_node(state))
    assert result["status"] == "RESEARCH_PARTIAL" and result["source_ids"] == [valid]
    task = result["research_results"][0]
    assert task["success"] and task["partial"] and task["delegation_verified"]
    assert "Recursion limit" in task["warnings"][0] and result["todos"][0]["status"] == "pending"
    assert updates.call_args.kwargs["result"] == task


@pytest.mark.parametrize("ids,agent", [([], None), (["a" * 16], "web_search_agent"), (["a" * 16], None)])
def test_recursion_without_valid_delegated_evidence_fails(monkeypatch, ids, agent):
    import workflow
    _interrupted_executor(monkeypatch, "uploaded_pdf", ids, agent)
    reader = Mock(return_value={"status": "not_found"})
    monkeypatch.setattr(workflow, "read_source", reader)
    result = asyncio.run(workflow.run_research_task(test_task))
    assert not result["success"] and result["source_ids"] == []
    assert "Recursion limit" in result["error"]
    if agent:
        reader.assert_not_called()


def test_recursion_recovery_does_not_override_source_scope(monkeypatch):
    import workflow
    _interrupted_executor(monkeypatch, "uploaded_pdf", ["a" * 16])
    reader = Mock()
    monkeypatch.setattr(workflow, "read_source", reader)
    with workflow.source_scope("web_search"):
        with pytest.raises(PermissionError):
            asyncio.run(execute_research_task(test_task))
    reader.assert_not_called()


def test_recursion_leaves_independent_success_intact(monkeypatch):
    import workflow
    async def execute(task):
        return dict(agent="document_reader_agent", delegation_verified=True, source_ids=[task["id"]],
                    partial=task["id"] == "partial")
    monkeypatch.setattr(workflow, "execute_with_retry", execute)
    state = {"sub_tasks": [{**test_task, "id": name} for name in ("done", "partial")],
             "todos": [{}, {}]}
    result = asyncio.run(workflow.researcher_node(state))
    assert result["source_ids"] == ["done", "partial"]
    assert result["status"] == "RESEARCH_PARTIAL"
    assert [t["status"] for t in result["todos"]] == ["completed", "pending"]
    assert "partial" not in result["research_results"][0]


def test_missing_tool_evidence_fails(monkeypatch):
    import workflow
    _fake_executor(monkeypatch, [])
    with pytest.raises(ValueError, match="No persisted evidence"):
        asyncio.run(execute_research_task(test_task))


def test_no_delegation_fails(monkeypatch):
    import workflow
    _fake_executor(monkeypatch, ["first"], delegated=False)
    with pytest.raises(RuntimeError, match="No valid DeepAgents delegation"):
        asyncio.run(execute_research_task(test_task))


@pytest.mark.parametrize("payload", [{}, {"source_ids": []}, {"source_ids": "wrong"}, {"source_ids": [None]}, {"source_ids": [" "]}])
def test_invalid_contract(payload):
    from workflow import extract_source_ids
    with pytest.raises(ValueError):
        extract_source_ids(payload)


@pytest.mark.parametrize("agent,tool,payload,expected", [
    ("web_search_agent", "fetch_article", {"status": "saved", "source_id": "a" * 32, "cached": True}, ["a" * 32]),
    ("student_analytics_agent", "execute_sql", {"source_id": "b" * 32, "rows": []}, ["b" * 32]),
    ("entity_extractor_agent", "save_entity_graph", {"status": "saved", "graph_id": "c" * 32,
     "source_id": "d" * 32, "json_persistence": {"status": "saved"}}, ["c" * 32]),
    ("entity_extractor_agent", "save_entity_graph", {"status": "error", "graph_id": "c" * 32}, []),
])
def test_exact_tool_references(agent, tool, payload, expected):
    from workflow import TaskEvidenceCollector
    from langchain_core.messages import ToolMessage
    collector = TaskEvidenceCollector(agent)
    run_id = uuid.uuid4()
    collector.on_tool_start({"name": tool}, "{}", run_id=run_id)
    collector.on_tool_end(ToolMessage(content=json.dumps(payload), tool_call_id="test"), run_id=run_id)
    assert collector.source_ids == expected


def test_concurrent_attempts_are_isolated():
    from workflow import TaskEvidenceCollector
    collectors = [TaskEvidenceCollector("web_search_agent") for _ in range(6)]
    def collect(index):
        callback = collectors[index]
        run_id, source_id = uuid.uuid4(), uuid.uuid4().hex
        callback.on_tool_start({"name": "fetch_article"}, "{}", run_id=run_id)
        callback.on_tool_end({"status": "saved", "source_id": source_id}, run_id=run_id)
        return source_id
    with ThreadPoolExecutor(max_workers=6) as pool:
        expected = list(pool.map(collect, range(6)))
    assert [c.source_ids for c in collectors] == [[sid] for sid in expected]


def test_cached_web_tool_callback(monkeypatch):
    import web_tools
    from workflow import TaskEvidenceCollector
    url, source_id = "https://example.org/cached", uuid.uuid4().hex
    monkeypatch.setattr(web_tools, "_fetched_articles", {url: {"status": "saved", "source_id": source_id, "url": url}})
    client = Mock(side_effect=AssertionError("Cache must not call an API"))
    monkeypatch.setattr(web_tools, "get_tavily_client", client)
    collector = TaskEvidenceCollector("web_search_agent")
    result = web_tools.fetch_article.invoke({"url": url}, config={"callbacks": [collector]})
    assert result["cached"] and collector.source_ids == [source_id]
    client.assert_not_called()


@pytest.mark.parametrize("interrupted", [False, True])
def test_retry_does_not_reuse_failed_attempt_references(monkeypatch, interrupted):
    import workflow
    import httpx
    from groq import BadRequestError
    calls = []
    async def invoke(inputs, config):
        collector = config["callbacks"][0]
        calls.append(collector)
        collector.on_tool_start({"name": "task"}, "", run_id=uuid.uuid4(),
                                inputs={"subagent_type": "document_reader_agent"})
        run_id = uuid.uuid4()
        collector.on_tool_start({"name": "search_documents"}, "{}", run_id=run_id)
        collector.on_tool_end({"chunks": [{"chunk_id": str(len(calls)) * 16}]}, run_id=run_id)
        if len(calls) == 1:
            raise BadRequestError("tool failure", response=httpx.Response(400, request=httpx.Request("POST", "https://example.org")),
                                  body={"error": {"code": "tool_use_failed"}})
        if interrupted:
            raise workflow.GraphRecursionError("Recursion limit reached")
        return _executor_result([])
    monkeypatch.setattr(workflow, "insightforge_research_executor", Mock(ainvoke=invoke))
    monkeypatch.setattr(workflow, "read_source", lambda sid: {
        "status": "success", "source_id": sid, "source_type": "pdf_chunk", "content": "stored passage"})
    result = asyncio.run(workflow.execute_with_retry(test_task))
    assert result["source_ids"] == ["2" * 16]
    assert result.get("partial", False) == interrupted
    assert calls[0] is not calls[1]


def test_partial_failure_and_persisted_statuses(monkeypatch):
    import workflow
    started = set()
    both_started = asyncio.Event()
    async def execute(task):
        if task["source_type"] == "entity_extraction":
            assert task["source_ids"] == ["pdf-id"]
            assert started == {"pdf", "web"}
            ids = ["graph-id"]
        else:
            started.add(task["id"])
            # Status writes run in worker threads, so one loop yield is not a
            # reliable concurrency test. Wait for both tasks explicitly.
            if len(started) == 2:
                both_started.set()
            await asyncio.wait_for(both_started.wait(), timeout=5)
            assert started == {"pdf", "web"}  # Both independent tasks started.
            if task["id"] == "web":
                raise ValueError("fetch failed")
            ids = ["pdf-id"]
        return {"agent": workflow.SOURCE_AGENT_MAP[task["source_type"]], "delegation_verified": True, "source_ids": ids}
    task_updates, run_updates = Mock(), Mock()
    monkeypatch.setattr(workflow, "execute_with_retry", execute)
    monkeypatch.setattr(workflow, "update_research_task_status", task_updates)
    monkeypatch.setattr(workflow, "update_research_run_status", run_updates)
    tasks = [{**test_task, "id": name, "source_type": source} for name, source in
             [("pdf", "uploaded_pdf"), ("web", "web_search"), ("entity", "entity_extraction")]]
    todos = [{"content": task["id"], "status": "pending"} for task in tasks]
    result = asyncio.run(workflow.researcher_node({"run_id": "test-run", "sub_tasks": tasks, "todos": todos}))
    assert result["status"] == "RESEARCH_PARTIAL"
    assert result["source_ids"] == ["pdf-id", "graph-id"]
    assert [call.kwargs["status"] for call in run_updates.call_args_list] == ["RESEARCHING", "RESEARCH_PARTIAL"]
    terminal = {call.kwargs["task_id"]: call.kwargs for call in task_updates.call_args_list if call.kwargs["status"] != "in_progress"}
    assert {key: value["status"] for key, value in terminal.items()} == {"pdf": "completed", "web": "failed", "entity": "completed"}
    assert terminal["web"]["result"]["error"] == "fetch failed"
    assert [todo["status"] for todo in result["todos"]] == ["completed", "pending", "completed"]


def test_pdf_specialist_search_limit(monkeypatch):
    """Exercise the installed middleware and actual specialist, without an LLM."""
    import agent
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
    from langchain_core.tools import tool
    class ToolModel(FakeMessagesListChatModel):
        def bind_tools(self, tools, **kwargs):
            return self
    calls = []
    @tool
    def search_documents(query: str) -> dict:
        """Return test references."""
        calls.append(query)
        return {"chunks": [{"chunk_id": "a" * 16}]}
    model = ToolModel(responses=[AIMessage(content="", tool_calls=[{
        "name": "search_documents", "args": {"query": str(i)}, "id": str(i)
    }]) for i in range(3)] + [AIMessage(content="Finished with retrieved references")])
    monkeypatch.setattr(agent, "llm", model)
    specialist = agent.create_research_agents([search_documents])["document_reader_agent"]
    assert specialist.config["recursion_limit"] == 12
    for _ in range(2):  # The search budget resets for each specialist invocation.
        result = asyncio.run(specialist.ainvoke({"messages": [{"role": "user", "content": "Find evidence"}]}))
        assert result["messages"][-1].content == "Finished with retrieved references"
        assert any("Tool call limit exceeded" in str(m.content) for m in result["messages"])
    assert calls == ["0", "1", "0", "1"]


def test_cancelled_researcher_closes_run_and_tasks(monkeypatch):
    import workflow
    cleanup = Mock()
    monkeypatch.setattr(workflow, "fail_unfinished_research_run", cleanup)
    monkeypatch.setattr(workflow, "update_research_run_status", Mock())
    monkeypatch.setattr(workflow, "update_research_task_status", Mock())
    async def check():
        started = asyncio.Event()
        async def execute(task):
            started.set()
            await asyncio.Event().wait()
        monkeypatch.setattr(workflow, "execute_with_retry", execute)
        task = asyncio.create_task(workflow.researcher_node({"run_id": "cancel-test", "sub_tasks": [test_task]}))
        await asyncio.wait_for(started.wait(), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    asyncio.run(check())
    cleanup.assert_called_once_with("cancel-test", "Research run cancelled")


@pytest.mark.parametrize("source_id", [None, "", "../secret", "a" * 31, "a" * 33])
def test_resolver_rejects_invalid_ids(source_id):
    from source_resolver import read_source
    assert read_source(source_id)["status"] == "invalid"


def test_client_created_once_across_threads(monkeypatch):
    import time
    import entity_store
    client = Mock()
    def create(**kwargs):
        time.sleep(0.02)  # Force overlapping first-use requests.
        return client
    factory = Mock(side_effect=create)
    monkeypatch.setattr(entity_store, "_qdrant_client", None)
    monkeypatch.setattr(entity_store, "QdrantClient", factory)
    with ThreadPoolExecutor(max_workers=4) as pool:
        clients = list(pool.map(lambda _: entity_store.get_qdrant_client(), range(8)))
    assert all(item is client for item in clients)
    factory.assert_called_once()
    entity_store.close_qdrant_client()
    entity_store.close_qdrant_client()
    client.close.assert_called_once()


def test_retrieval_cache_tracks_client_owner(monkeypatch):
    import document_tools as tools
    clients = [Mock(), Mock()]
    monkeypatch.setattr(tools, "HuggingFaceEmbeddings", Mock())
    monkeypatch.setattr(tools, "FastEmbedSparse", Mock())
    monkeypatch.setattr(tools, "CrossEncoder", Mock())
    factory = Mock(side_effect=lambda client, *args: Mock(client=client))
    monkeypatch.setattr(tools, "get_vector_store", factory)
    tools._load_retrieval_components.cache_clear()
    try:
        for client in clients:
            monkeypatch.setattr(tools, "get_qdrant_client", lambda: client)
            first = tools.get_retrieval_components()
            assert first is tools.get_retrieval_components()
            assert first[0] is client and first[1].client is client
        assert factory.call_count == 2
        for client in clients:
            client.close.assert_not_called()
    finally:
        tools._load_retrieval_components.cache_clear()


def test_sql_retriever_borrows_shared_client(monkeypatch):
    from student_analytics import sql_retriever as sql
    client = Mock()
    monkeypatch.setattr(sql, "get_qdrant_client", lambda: client)
    monkeypatch.setattr(sql, "HuggingFaceEmbeddings", Mock())
    factory = Mock(return_value=Mock(similarity_search=Mock(return_value=[])))
    monkeypatch.setattr(sql, "QdrantVectorStore", factory)
    assert sql.retrieve_sql_context.invoke({"question": "retention"}) == "No relevant SQL knowledge found."
    assert factory.call_args.kwargs["client"] is client
    client.close.assert_not_called()


def verify_persisted_run(run_id, expected_status="RESEARCH_COMPLETED"):
    """Read back only this run's database records and exact evidence references."""
    from research_store import engine
    from sqlalchemy import text
    from source_resolver import read_source
    with engine.connect() as connection:
        status = connection.execute(text("SELECT status FROM insightforge.research_runs WHERE run_id=:run_id"), {"run_id": run_id}).scalar_one()
        tasks = connection.execute(text("SELECT task_id, status, content FROM insightforge.research_tasks WHERE run_id=:run_id ORDER BY task_id"), {"run_id": run_id}).mappings().all()
    print(f"Persisted run {run_id}: {status}; {len(tasks)} tasks", flush=True)
    for task in tasks:
        result = json.loads(task["content"]) if isinstance(task["content"], str) else task["content"]
        print(f"  {task['task_id']}: {task['status']}; {len(result.get('source_ids', []))} sources", flush=True)
        assert task["status"] == ("completed" if result["success"] else "failed")
        for source_id in result["source_ids"]:
            evidence = read_source(source_id)
            assert evidence["status"] == "success", evidence.get("message")
            if evidence["source_type"] == "entity_graph":
                from entity_store import get_qdrant_client, ENTITY_COLLECTION
                parent_id = evidence["metadata"]["source_id"]
                point_ids = [str(uuid.uuid5(uuid.NAMESPACE_URL,
                    f"{parent_id}:{source_id}:{entity.get('id') or f'entity_{index}'}"))
                    for index, entity in enumerate(evidence["content"]["entities"])
                    if str(entity.get("name", "")).strip()]
                if point_ids:
                    points = get_qdrant_client().retrieve(ENTITY_COLLECTION, point_ids, with_vectors=False)
                    assert len(points) == len(set(point_ids)), f"Missing entity index points for {source_id}"
        if result.get("error"):
            print(f"  Failure: {result['error']}", flush=True)
    assert tasks and status == expected_status, f"Integrated run ended as {status}"
    assert all(task["status"] == "completed" for task in tasks)
    print("PERSISTENCE PASS: PostgreSQL results and all exact evidence references verified", flush=True)


def check_cancellation_persistence():
    """Check real PostgreSQL cleanup and late writes without model/API calls."""
    from research_store import (engine, create_research_run, save_research_tasks,
        update_research_task_status, update_research_run_status, fail_unfinished_research_run)
    from sqlalchemy import text
    run_id = create_research_run("Cancellation persistence validation only; no research or LLM calls")
    tasks = [{**test_task, "id": name, "priority": i + 1} for i, name in enumerate(("done", "running", "queued"))]
    save_research_tasks(run_id, tasks)
    update_research_run_status(run_id, "RESEARCHING")
    completed = {"success": True, "source_ids": [], "validation_only": True}
    update_research_task_status(run_id, "done", "completed", completed)
    # Cancel the real Researcher coroutine while its specialist is waiting;
    # only model execution is mocked, PostgreSQL lifecycle writes are real.
    async def cancel_running_node():
        import workflow
        started = asyncio.Event()
        async def waiting_specialist(task):
            started.set()
            await asyncio.Event().wait()
        pending = [tasks[1], {**tasks[2], "source_type": "entity_extraction"}]
        with patch.object(workflow, "execute_with_retry", waiting_specialist):
            running = asyncio.create_task(workflow.researcher_node({"run_id": run_id, "sub_tasks": pending}))
            await asyncio.wait_for(started.wait(), 10)
            running.cancel()
            try:
                await running
            except asyncio.CancelledError:
                pass  # Expected cancellation; assertions below verify actual cleanup.
    asyncio.run(cancel_running_node())
    # Simulate worker threads finishing after cancellation: neither can reopen it.
    update_research_task_status(run_id, "running", "in_progress")
    update_research_task_status(run_id, "running", "completed", completed)
    with engine.connect() as connection:
        status = connection.execute(text("SELECT status FROM insightforge.research_runs WHERE run_id=:id"), {"id": run_id}).scalar_one()
        rows = connection.execute(text("SELECT task_id,status,content FROM insightforge.research_tasks WHERE run_id=:id"), {"id": run_id}).mappings().all()
    assert status == "RESEARCH_FAILED"
    assert {r["task_id"]: r["status"] for r in rows} == {"done": "completed", "running": "failed", "queued": "failed"}
    assert json.loads(next(r["content"] for r in rows if r["task_id"] == "done")) == completed
    print(f"CANCELLATION PERSISTENCE PASS: {run_id}; completed data preserved; no stale tasks", flush=True)


async def check_compiled_workflow():
    import signal
    from workflow import workflow
    task = asyncio.current_task()
    previous = signal.signal(signal.SIGTERM, lambda *_: task.cancel())
    try:
        # Bound this validation's total runtime as well as the specialist search budget.
        result = await asyncio.wait_for(workflow.ainvoke({"research_brief": (
            "Compare international student withdrawals in our university database for 2025 "
            "with Australian retention research from 2021-2026 and the uploaded university reports. "
            "Then extract entities and relationships from the collected evidence."
        )}, config={"recursion_limit": 50}), timeout=600)
        print(f"COMPILED WORKFLOW: {result['status']}; run {result['run_id']}", flush=True)
        assert result["todos"] and all(t["status"] == "completed" for t in result["todos"])
        originals = {sid for r in result["research_results"] if r["agent"] != "entity_extractor_agent" for sid in r["source_ids"]}
        assert originals.issubset(result["source_ids"])
        print(f"TODO PASS: {len(result['todos'])} completed; all {len(originals)} original references retained", flush=True)
        # New: the compiled graph now ends after Synthesis, without a Writer.
        from synthesis_schema import EvidenceBundle
        from synthesis_agent import count_bundle_tokens
        from pathlib import Path
        assert result["status"] == "SYNTHESIS_COMPLETED"
        bundle = EvidenceBundle.model_validate(result["evidence_bundle"])
        assert count_bundle_tokens(bundle) <= result["synthesis_metadata"]["token_budget"]["budget"]
        verify_persisted_run(result["run_id"], "SYNTHESIS_COMPLETED")
        artifact = Path("data") / f"synthesis_validation_{result['run_id']}.json"
        artifact.write_text(json.dumps({"run_id": result["run_id"], "evidence_bundle": result["evidence_bundle"],
            "synthesis_metadata": result["synthesis_metadata"]}, indent=2, ensure_ascii=False), encoding="utf-8")
        print("FINAL BUNDLE:", artifact, json.dumps(result["synthesis_metadata"]), flush=True)
    finally:
        signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    import sys
    import document_tools
    from entity_store import close_qdrant_client

    try:
        if "--verify-run" in sys.argv:
            verify_persisted_run(sys.argv[sys.argv.index("--verify-run") + 1])
        elif "--compiled" in sys.argv:
            check_cancellation_persistence()
            asyncio.run(check_compiled_workflow())
        else:
            check_storage_coexistence()
        if not any(flag in sys.argv for flag in ("--storage-only", "--verify-run", "--compiled")):
            with patch.object(document_tools, "ask_retriever", wraps=document_tools.ask_retriever) as retrieval:
                for run in range(1, 4):
                    before = retrieval.call_count
                    print(f"\n=== LIVE HANDOFF {run}/3 ===", flush=True)
                    # Previous sync call returned an unawaited coroutine after async migration.
                    result = asyncio.run(execute_research_task(test_task))
                    assert result["delegation_verified"]
                    assert result["source_ids"]
                    assert retrieval.call_count > before, "Document specialist did not actually retrieve PDFs"
                    print(f"HANDOFF {run}/3 PASS: {result}", flush=True)
    finally:
        close_qdrant_client()
