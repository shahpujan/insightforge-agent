"""Offline watchlist routes, with no database, scheduled research or Slack."""
import sys
from unittest.mock import Mock
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import watchlist_api as api


@pytest.fixture
def client(monkeypatch):
    jobs, store = Mock(), Mock()
    monkeypatch.setitem(sys.modules, "scheduler", jobs)
    monkeypatch.setenv("WATCHLIST_SCHEDULER_ENABLED", "true")
    monkeypatch.setattr(api, "store", store)
    app = FastAPI()
    app.include_router(api.router)
    with TestClient(app) as http:
        jobs.start_scheduler.assert_called_once()
        yield http, store, jobs
    jobs.stop_scheduler.assert_called_once()


def test_topic_lifecycle(client, monkeypatch):
    http, store, jobs = client
    key = str(uuid4())
    monkeypatch.setenv("INSIGHTFORGE_SLACK_WEBHOOK", "private-value")
    body = dict(topic="Retail trends", schedule_frequency="weekly")
    item = dict(body, watchlist_id=key, is_active=True)
    store.create_watchlist_item.return_value = key
    store.get_watchlist_item.return_value = item
    store.list_watchlist_items.return_value = [item]
    result = http.post("/watchlist", json=dict(body, slack_enabled=True))
    assert result.status_code == 201 and result.json() == item
    store.create_watchlist_item.assert_called_once_with(**body, slack_webhook_ref="INSIGHTFORGE_SLACK_WEBHOOK")
    jobs.register_watchlist_job.assert_called_once_with(item)
    assert http.get("/watchlist").json() == {"items": [item], "scheduler_running": True}
    path = "/watchlist/" + key
    assert http.get(path).json() == item
    store.update_watchlist_item.return_value = dict(item, is_active=False)
    assert not http.patch(path, json={"is_active": False}).json()["is_active"]
    jobs.remove_watchlist_job.assert_called_once_with(key)
    store.update_watchlist_item.return_value = dict(item, schedule_frequency="daily")
    assert http.patch(path, json={"is_active": True, "schedule_frequency": "daily"}).is_success
    jobs.register_watchlist_job.assert_called_with(store.update_watchlist_item.return_value)
    assert http.delete(path).status_code == 204
    assert jobs.remove_watchlist_job.call_count == 2


def test_invalid_and_running_topics(client):
    http, store, jobs = client
    for body in [dict(topic=" ", schedule_frequency="weekly"),
                 dict(topic="Test", schedule_frequency="monthly"),
                 dict(topic="Test", schedule_frequency="daily", webhook_url="forbidden")]:
        assert http.post("/watchlist", json=body).status_code == 422
    store.create_watchlist_item.assert_not_called()
    path = "/watchlist/" + str(uuid4())
    store.update_watchlist_item.return_value = None
    store.delete_watchlist_item.return_value = False
    assert http.patch(path, json={"is_active": False}).status_code == 409
    assert http.delete(path).status_code == 409
    jobs.remove_watchlist_job.assert_not_called()
    store.get_watchlist_item.return_value = None
    assert http.get(path).status_code == 404


def test_alert_feed(client):
    http, store, _ = client
    key = str(uuid4())
    store.get_alerts.return_value = [{"alert_id": key, "added_findings": ["New finding"]}]
    assert http.get("/watchlist/alerts?unread_only=true").json() == store.get_alerts.return_value
    store.get_alerts.assert_called_once_with(None, unread_only=True)
    path = f"/watchlist/alerts/{key}/read"
    assert http.patch(path).status_code == 204
    store.mark_alert_as_read.assert_called_once_with(key)
    store.mark_alert_as_read.return_value = False
    assert http.patch(path).status_code == 404
