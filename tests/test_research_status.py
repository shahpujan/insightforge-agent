import json
import sys
import unittest
from unittest.mock import AsyncMock, Mock, patch
from uuid import uuid4

from pytest import MonkeyPatch
from sqlalchemy.exc import SQLAlchemyError

import research_store

# Isolate the API without unloading unrelated imports such as NumPy.
with MonkeyPatch.context() as modules:
    modules.setitem(sys.modules, "workflow", Mock())
    modules.setitem(sys.modules, "source_resolver", Mock())
    modules.delitem(sys.modules, "api", raising=False)
    import api
    sys.modules.pop("api")


class ResearchStatusTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.run_id = uuid4()
        self.request = Mock(is_disconnected=AsyncMock(return_value=False))
        engine = self.enterContext(patch.object(research_store, "engine"))
        self.execute = engine.connect.return_value.__enter__.return_value.execute
        self.first = self.execute.return_value.mappings.return_value.first
        self.enterContext(patch.object(api.asyncio, "sleep", new_callable=AsyncMock))

    async def test_prior_reports_round_trip_with_pdf(self):
        tasks = [dict(id=f"T{i}", query="Compare", source_type=kind, priority=i, time_horizon="2025")
                 for i, kind in enumerate(["uploaded_pdf", "prior_report"], 1)]
        with patch.object(research_store, "engine") as engine:
            research_store.save_research_tasks(str(self.run_id), tasks)
            insert = engine.begin.return_value.__enter__.return_value.execute
            insert.assert_called_once()
            records = insert.call_args.args[1]
        self.assertEqual([r["source_type"] for r in records], ["uploaded_pdf", "memory"])
        self.first.return_value = {"status": "PLANNING", "tasks": records}
        result = research_store.get_research_status(str(self.run_id))
        self.assertEqual([t["source_type"] for t in result["tasks"]], ["uploaded_pdf", "prior_report"])
        self.assertEqual(tasks[1]["source_type"], "prior_report")

    async def test_completed_run_streams_once(self):
        row = {
            "run_id": str(self.run_id), "research_brief": "Market trends",
            "status": "COMPLETE", "needs_clarification": False,
            "clarification_question": None, "created_at": "2026-01-01",
            "updated_at": "2026-01-02",
            "tasks": [{"task_id": 1, "query": "Demand", "source_type": "web",
                       "priority": 1, "time_horizon": "2026", "status": "completed"}],
        }
        self.first.return_value = row
        response = await api.research_status(self.run_id, self.request)
        events = [event async for event in response.body_iterator]
        self.assertEqual(events, [f"data: {json.dumps(row)}\n\n"])
        self.execute.assert_called_once()
        self.assertEqual(self.execute.call_args.args[1], {"run_id": str(self.run_id)})

    async def test_no_usable_evidence_has_a_safe_terminal_message(self):
        for status in ("RESEARCH_FAILED", "SYNTHESIS_FAILED", "WRITER_FAILED"):
            self.first.return_value = {"status": status}
            response = await api.research_status(self.run_id, self.request)
            events = [event async for event in response.body_iterator]
            self.assertEqual(len(events), 1)
            self.assertIn("evidence", json.loads(events[0][6:])["error_message"])

    async def test_missing_run_and_initial_database_error(self):
        self.first.side_effect = [None, SQLAlchemyError()]
        for code in (404, 503):
            with self.assertRaises(api.HTTPException) as error:
                await api.research_status(self.run_id, self.request)
            self.assertEqual(error.exception.status_code, code)

    async def test_disconnect_stops_polling(self):
        self.first.return_value = {"status": "PLANNING", "tasks": []}
        self.request.is_disconnected.side_effect = [False, True]
        response = await api.research_status(self.run_id, self.request)
        self.assertEqual(len([event async for event in response.body_iterator]), 1)
        self.execute.assert_called_once()

    async def test_database_error_closes_stream(self):
        self.first.side_effect = [{"status": "PLANNING"}, SQLAlchemyError("private")]
        response = await api.research_status(self.run_id, self.request)
        first, last = [event async for event in response.body_iterator]
        self.assertIn("PLANNING", first)
        self.assertTrue(last.startswith("event: error\n"))
        self.assertNotIn("private", last)
