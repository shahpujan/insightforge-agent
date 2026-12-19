"""Offline scheduler tests with no database, research or model calls."""
import asyncio
import importlib
import sys
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

import pytest
import httpx

import slack_service
import watchlist_store as store


@pytest.fixture
def job(monkeypatch):
    for name in ("watchlist_service", "scheduler", "diff_agent"):
        monkeypatch.setitem(sys.modules, name, None)
        sys.modules.pop(name)
    workflow = Mock(ainvoke=AsyncMock(return_value={"status": "COMPLETE", "run_id": "new"}))
    monkeypatch.setitem(sys.modules, "workflow", SimpleNamespace(workflow=workflow))
    monkeypatch.setitem(sys.modules, "source_resolver", Mock())
    monkeypatch.setattr("langchain_groq.ChatGroq", Mock())
    diff = importlib.import_module("diff_agent")
    changes = dict(added_findings=[], removed_findings=[], changed_findings=[])
    monkeypatch.setattr(diff, "diff_reports", Mock(return_value=changes))
    service = importlib.import_module("watchlist_service")
    notify = AsyncMock(return_value=True)
    webhook = Mock(return_value="INSIGHTFORGE_SLACK_WEBHOOK")
    monkeypatch.setattr(service, "send_slack_notification", notify)
    monkeypatch.setattr(service, "get_slack_webhook_ref", webhook)
    scheduler = importlib.import_module("scheduler")
    item = dict(topic="Demand", is_active=True, last_successful_run_id="old")
    monkeypatch.setattr(scheduler, "get_watchlist_item", Mock(return_value=item))
    monkeypatch.setattr(scheduler, "claim_execution", Mock(return_value="token"))
    monkeypatch.setattr(scheduler, "release_execution", Mock())
    monkeypatch.setattr(scheduler, "finish_execution", Mock(return_value=True))
    service.read_source.side_effect = lambda key: {
        "status": "success", "metadata": {"title": "Demand"}, "content": key}
    engine = MagicMock()
    monkeypatch.setattr(service, "engine", engine)
    monkeypatch.setattr(store, "engine", engine)
    tx = engine.begin.return_value
    execute = tx.__enter__.return_value.execute
    inserted = execute.return_value.mappings.return_value.first
    inserted.return_value = {"id": "ok"}
    return SimpleNamespace(s=scheduler, item=item, workflow=workflow, diff=diff.diff_reports,
                           notify=notify, webhook=webhook,
                           read=service.read_source, tx=tx, execute=execute, inserted=inserted,
                           run=lambda: asyncio.run(scheduler.run_watchlist_item("watch")))


@pytest.mark.parametrize("previous", [None, "old"])
def test_baseline_and_no_changes(job, previous):
    job.item["last_successful_run_id"] = previous
    job.run()
    job.notify.assert_not_awaited()
    assert job.diff.call_count == int(bool(previous))
    assert job.read.call_count == 1 + int(bool(previous))
    job.execute.assert_called_once()
    sql, params = job.execute.call_args.args
    assert "UPDATE insightforge.watchlist" in str(sql)
    assert params["run_id"] == "new" and params["token"] == "token"
    job.tx.__exit__.assert_called_once_with(None, None, None)
    job.s.release_execution.assert_called_once_with("watch", "token")


@pytest.mark.parametrize("kind", ["added", "removed", "changed"])
def test_alert_and_baseline_share_transaction(job, kind):
    job.diff.return_value[kind + "_findings"] = ["Material finding"]
    committed = []
    job.notify.side_effect = lambda *args: committed.append(job.tx.__exit__.called)
    job.run()
    assert committed == [True]
    job.notify.assert_awaited_once_with("INSIGHTFORGE_SLACK_WEBHOOK", "Demand", job.diff.return_value)
    job.diff.assert_called_once_with(
        {"research_brief": "Demand", "markdown_report": "report_old"},
        {"research_brief": "Demand", "markdown_report": "report_new"})
    insert, update = job.execute.call_args_list
    assert "ON CONFLICT" in str(insert.args[0])
    assert insert.args[1][kind] == '["Material finding"]'
    assert insert.args[1]["previous"] == "old" and insert.args[1]["current"] == "new"
    assert update.args[1]["run_id"] == "new"
    job.tx.__enter__.assert_called_once()
    job.tx.__exit__.assert_called_once_with(None, None, None)
    job.s.finish_execution.assert_not_called()


@pytest.mark.parametrize("status", ["RESEARCH_FAILED", "INPUT_POLICY_FAILED", "OUTPUT_POLICY_FAILED",
                                    "OUTPUT_GUARDRAIL_FAILED", "CLARIFICATION_REQUIRED"])
def test_unsuccessful_research(job, status):
    job.workflow.ainvoke.return_value = {"status": status}
    job.run()
    job.notify.assert_not_awaited()
    job.read.assert_not_called()
    job.diff.assert_not_called()
    job.s.finish_execution.assert_called_once_with("watch", "token")
    job.s.release_execution.assert_called_once_with("watch", "token")


@pytest.mark.parametrize("failure", ["research", "current", "previous", "diff", "invalid",
                                     "alert", "duplicate", "stale"])
def test_failure_keeps_baseline_and_releases(job, failure, caplog):
    error = RuntimeError("private provider details")
    job.diff.return_value["added_findings"] = ["New"]
    if failure == "research":
        job.workflow.ainvoke.side_effect = error
    elif failure == "current":
        job.item["last_successful_run_id"] = None
        job.read.side_effect = error
    elif failure == "previous":
        job.read.side_effect = [job.read.side_effect("new"), {"status": "not_found"}]
    elif failure == "diff":
        job.diff.side_effect = error
    elif failure == "invalid":
        job.diff.return_value = {}
    elif failure == "alert":
        job.execute.side_effect = error
    elif failure == "duplicate":
        job.inserted.return_value = None
    else:
        job.inserted.side_effect = [{"alert_id": "saved"}, None]

    with pytest.raises(RuntimeError, match="Watchlist execution failed"):
        job.run()
    assert "private provider details" not in caplog.text
    job.notify.assert_not_awaited()
    job.webhook.assert_not_called()
    if failure in {"alert", "duplicate", "stale"}:
        assert job.tx.__exit__.call_args.args[0] is RuntimeError
    else:
        job.execute.assert_not_called()
    job.s.finish_execution.assert_called_once_with("watch", "token")
    job.s.release_execution.assert_called_once_with("watch", "token")


def test_claim_loser_does_nothing(job):
    job.s.claim_execution.return_value = None
    job.run()
    job.workflow.ainvoke.assert_not_awaited()
    job.notify.assert_not_awaited()
    job.s.release_execution.assert_not_called()
    job.s.finish_execution.assert_not_called()


def test_missing_webhook_skips_delivery(job):
    job.diff.return_value["changed_findings"] = ["Changed"]
    job.webhook.return_value = None
    job.run()
    job.webhook.assert_called_once_with("watch", "new")
    job.notify.assert_not_awaited()
    job.tx.__exit__.assert_called_once_with(None, None, None)


@pytest.mark.parametrize("raises", [False, True])
def test_slack_failure_preserves_committed_alert(job, raises, caplog):
    job.diff.return_value["added_findings"] = ["New"]
    job.notify.return_value = False
    if raises:
        job.notify.side_effect = RuntimeError("https://hooks.slack.com/services/private")
    job.run()
    job.notify.assert_awaited_once()
    job.tx.__exit__.assert_called_once_with(None, None, None)
    job.s.finish_execution.assert_not_called()
    job.s.release_execution.assert_called_once_with("watch", "token")
    assert "hooks.slack.com" not in caplog.text


def test_internal_webhook_allowlist(monkeypatch):
    row = {"slack_webhook_ref": "INSIGHTFORGE_SLACK_WEBHOOK"}
    monkeypatch.setattr(store, "_one", Mock(return_value=row))
    assert store.get_slack_webhook_ref("watch", "new") == row["slack_webhook_ref"]
    for invalid in ("OTHER_WEBHOOK", "https://hooks.slack.com/services/private"):
        row["slack_webhook_ref"] = invalid
        with pytest.raises(ValueError):
            store.get_slack_webhook_ref("watch", "new")


def test_httpx_does_not_log_webhook(monkeypatch, caplog):
    ref = "INSIGHTFORGE_SLACK_TEST"
    monkeypatch.setenv(ref, "https://hooks.slack.com/services/private")
    transport = httpx.MockTransport(lambda request: httpx.Response(200, text="ok"))
    client = httpx.AsyncClient(transport=transport)
    monkeypatch.setattr(httpx, "AsyncClient", Mock(return_value=client))
    caplog.set_level("INFO", logger="httpx")
    assert asyncio.run(slack_service.send_slack_notification(ref, "Demand", {}))
    assert "hooks.slack.com" not in caplog.text


@pytest.mark.parametrize("frequency,days", [("daily", 1), ("weekly", 7)])
def test_interval_is_anchored_to_due_time(job, frequency, days):
    due = datetime(2026, 1, 1, tzinfo=timezone.utc)
    job.s.register_watchlist_job(dict(watchlist_id="watch", schedule_frequency=frequency, next_run=due))
    scheduled = job.s.scheduler.get_job("watch")
    assert scheduled.max_instances == 1 and scheduled.coalesce
    assert scheduled.next_run_time == due
    assert scheduled.trigger.get_next_fire_time(due, due) == due + timedelta(days=days)
    job.run()
    assert "date_bin" in str(job.execute.call_args.args[0])
