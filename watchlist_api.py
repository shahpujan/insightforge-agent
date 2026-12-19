"""Watchlist controls for the single-user InsightForge API."""
import os
from contextlib import asynccontextmanager
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

import watchlist_store as store


@asynccontextmanager
async def watchlist_lifespan(app):
    # Only the designated API process should launch paid scheduled research.
    app.state.watchlist_jobs = None
    if os.getenv("WATCHLIST_SCHEDULER_ENABLED", "").lower() == "true":
        import scheduler
        scheduler.start_scheduler()
        app.state.watchlist_jobs = scheduler
    try:
        yield
    finally:
        if app.state.watchlist_jobs:
            app.state.watchlist_jobs.stop_scheduler()
            app.state.watchlist_jobs = None


router = APIRouter(prefix="/watchlist", tags=["Watchlist"], lifespan=watchlist_lifespan)
Frequency = Literal["daily", "weekly"]


class NewTopic(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    topic: str = Field(min_length=1, max_length=500)
    schedule_frequency: Frequency
    next_run: AwareDatetime | None = None
    slack_enabled: bool = False


class TopicUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    topic: str | None = Field(None, min_length=1, max_length=500)
    schedule_frequency: Frequency | None = None
    next_run: AwareDatetime | None = None
    is_active: bool | None = None
    slack_enabled: bool | None = None


def _fields(body):
    fields = body.model_dump(exclude_unset=True, exclude_none=True)
    if not fields:
        raise HTTPException(422, "Provide a watchlist change.")
    if "slack_enabled" in fields:
        enabled = fields.pop("slack_enabled")
        if enabled and not os.getenv("INSIGHTFORGE_SLACK_WEBHOOK"):
            raise HTTPException(422, "Slack is not configured on this server.")
        fields["slack_webhook_ref"] = "INSIGHTFORGE_SLACK_WEBHOOK" if enabled else None
    return fields


def _sync(request, item):
    jobs = getattr(request.app.state, "watchlist_jobs", None)
    if jobs:
        if item["is_active"]:
            jobs.register_watchlist_job(item)
        else:
            jobs.remove_watchlist_job(str(item["watchlist_id"]))
    return item


@router.get("")
def list_topics(request: Request):
    return {"items": store.list_watchlist_items(),
            "scheduler_running": bool(getattr(request.app.state, "watchlist_jobs", None))}


@router.post("", status_code=201)
def create_topic(body: NewTopic, request: Request):
    item_id = store.create_watchlist_item(**_fields(body))
    return _sync(request, get_topic(UUID(item_id)))


@router.get("/alerts")
def alerts(watchlist_id: UUID | None = None, unread_only: bool = False):
    return store.get_alerts(str(watchlist_id) if watchlist_id else None, unread_only=unread_only)


@router.patch("/alerts/{alert_id}/read", status_code=204)
def read_alert(alert_id: UUID):
    if not store.mark_alert_as_read(str(alert_id)):
        raise HTTPException(404, "Alert not found.")


@router.get("/{watchlist_id}")
def get_topic(watchlist_id: UUID):
    item = store.get_watchlist_item(str(watchlist_id))
    if not item:
        raise HTTPException(404, "Watchlist topic not found.")
    return item


@router.patch("/{watchlist_id}")
def update_topic(watchlist_id: UUID, body: TopicUpdate, request: Request):
    item = store.update_watchlist_item(str(watchlist_id), **_fields(body))
    if not item:
        get_topic(watchlist_id)
        raise HTTPException(409, "Wait for the current research run to finish.")
    return _sync(request, item)


@router.delete("/{watchlist_id}", status_code=204)
def delete_topic(watchlist_id: UUID, request: Request):
    if not store.delete_watchlist_item(str(watchlist_id)):
        get_topic(watchlist_id)
        raise HTTPException(409, "Wait for the current research run to finish.")
    _sync(request, {"watchlist_id": watchlist_id, "is_active": False})
