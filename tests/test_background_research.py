import asyncio
import json
import sys
import unittest
from unittest.mock import AsyncMock, Mock, patch
from uuid import uuid4

from httpx import ASGITransport, AsyncClient
from pytest import MonkeyPatch

import research_store

# Load the real initializer and API without loading the research agents.
with MonkeyPatch.context() as modules:
    for name in ("source_resolver", "writer_agent", "fact_checker_agent", "deep_agent"):
        modules.setitem(sys.modules, name, Mock(ResearchSubTask=dict))
    modules.delitem(sys.modules, "workflow", raising=False)
    modules.delitem(sys.modules, "api", raising=False)
    import workflow
    import api
    sys.modules.pop("api")
    sys.modules.pop("workflow")


class BackgroundResearchTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.run_id = str(uuid4())
        self.create = self.enterContext(patch.object(api, "create_research_run", return_value=self.run_id))
        self.cleanup = self.enterContext(patch.object(api, "fail_unfinished_research_run"))
        self.invoke = AsyncMock(return_value={"status": "COMPLETE"})
        self.enterContext(patch.object(api, "workflow", Mock(ainvoke=self.invoke)))

    async def test_response_precedes_workflow_and_reuses_id(self):
        messages = []

        async def send(message):
            self.invoke.assert_not_awaited()
            messages.append(message)

        scope = {
            "type": "http", "method": "POST", "path": "/research/run",
            "query_string": b"", "headers": [(b"content-type", b"application/json")],
        }
        receive = AsyncMock(return_value={
            "type": "http.request", "body": b'{"research_brief":"  Demand  "}',
        })
        await api.app(scope, receive, send)
        self.assertEqual(messages[0]["status"], 202)
        self.assertEqual(json.loads(messages[1]["body"])["run_id"], self.run_id)
        self.create.assert_called_once_with("Demand")
        self.invoke.assert_awaited_once()
        state = self.invoke.await_args.args[0]
        self.assertEqual(state["run_id"], self.run_id)
        with patch.object(workflow, "create_research_run") as create:
            self.assertEqual(workflow.initialize_run_node(state)["run_id"], self.run_id)
            create.assert_not_called()
        self.cleanup.assert_not_called()

    async def test_consecutive_runs_and_streams_on_same_app(self):
        ids = [str(uuid4()) for _ in range(3)]
        self.create.side_effect = ids
        completed = {}

        async def finish(state):
            self.assertEqual(state["source_ids"], [])
            self.assertEqual(state["writer_attempts"], 0)
            state["source_ids"].append("only-this-run")
            rid = state["run_id"]
            completed[rid] = {"run_id": rid, "status": "COMPLETE",
                              "research_brief": state["research_brief"]}
            return completed[rid]

        self.invoke.side_effect = finish
        self.enterContext(patch.object(api, "get_research_status", side_effect=completed.get))
        async with AsyncClient(transport=ASGITransport(app=api.app), base_url="http://test") as client:
            for index, rid in enumerate(ids):
                brief = f"Research topic {index}"
                response = await client.post("/research/run", json={
                    "research_brief": brief, "selected_sources": ["web_search"]})
                self.assertEqual(response.status_code, 202)
                self.assertEqual(response.json()["run_id"], rid)
                stream = await asyncio.wait_for(client.get(f"/research/status/{rid}"), timeout=5)
                self.assertEqual(stream.status_code, 200)
                self.assertEqual(stream.text, f"data: {json.dumps(completed[rid])}\n\n")
                self.assertEqual(completed[rid]["research_brief"], brief)
        self.assertEqual(self.create.call_count, len(ids))
        self.assertEqual(self.invoke.await_count, len(ids))
        self.cleanup.assert_not_called()

    def test_standalone_creates_run(self):
        with patch.object(workflow, "create_research_run", return_value=self.run_id) as create:
            result = workflow.initialize_run_node({"research_brief": "Demand"})
            create.assert_called_once_with("Demand")
            self.assertEqual(result["run_id"], self.run_id)

    async def test_exception_closes_run(self):
        self.invoke.side_effect = RuntimeError("interrupted")
        await api.execute_research(self.run_id, "Demand")
        self.cleanup.assert_called_once_with(self.run_id, "Workflow failed: RuntimeError")

    async def test_cancel_closes_run_and_propagates(self):
        self.invoke.side_effect = asyncio.CancelledError()
        with self.assertRaises(asyncio.CancelledError):
            await api.execute_research(self.run_id, "Demand")
        self.cleanup.assert_called_once_with(self.run_id, "Research run cancelled")

    async def test_unexpected_early_return(self):
        self.invoke.return_value = {"status": "RESEARCH_PARTIAL"}
        await api.execute_research(self.run_id, "Demand")
        self.cleanup.assert_called_once()

    async def test_terminal_results_are_preserved(self):
        for status in research_store.TERMINAL_STATUSES:
            self.invoke.return_value = {"status": status}
            await api.execute_research(self.run_id, "Demand")
        self.cleanup.assert_not_called()

    def test_late_cleanup_skips_tasks_when_run_already_terminal(self):
        with patch.object(research_store, "engine") as engine:
            execute = engine.begin.return_value.__enter__.return_value.execute
            execute.return_value.first.return_value = None
            research_store.fail_unfinished_research_run(self.run_id, "late cancellation")
            execute.assert_called_once()
            statement = execute.call_args.args[0]
            self.assertIn("status NOT IN", str(statement))
            self.assertIn("COMPLETE", statement.compile().params["terminal"])
