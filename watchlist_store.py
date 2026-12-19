"""PostgreSQL watchlists and alerts. No scheduling or webhook delivery."""

import json
import re
from contextlib import nullcontext
from datetime import datetime
from uuid import uuid4

from sqlalchemy import text

from research_store import engine


# Only these fields may leave the store in an item response.
_FIELDS = """
    watchlist_id, topic, schedule_frequency, is_active, last_run, next_run,
    last_successful_run_id, created_at, updated_at, claimed_at,
    claim_token IS NOT NULL AS is_running,
    slack_webhook_ref IS NOT NULL AS slack_configured
"""
_INTERVAL = {"daily": "24 hours", "weekly": "168 hours"}


def _topic(value: str) -> str:
    if not isinstance(value, str) or not 1 <= len(value.strip()) <= 500:
        raise ValueError("Topic must contain 1 to 500 characters")
    return value.strip()


def _interval(frequency: str) -> str:
    if not isinstance(frequency, str) or frequency not in _INTERVAL:
        raise ValueError("Schedule frequency must be daily or weekly")
    return _INTERVAL[frequency]


def _webhook_ref(value: str | None) -> str | None:
    if value is not None and (
        not isinstance(value, str) or not re.fullmatch(r"INSIGHTFORGE_SLACK_[A-Z0-9_]{1,80}", value)
    ):
        raise ValueError("Provide an INSIGHTFORGE_SLACK_ environment variable name only")
    return value


def _timestamp(value: datetime | None) -> datetime | None:
    if value is not None and (not isinstance(value, datetime) or value.utcoffset() is None):
        raise ValueError("next_run must be timezone-aware")
    return value


def _one(sql: str, *, connection=None, **params) -> dict | None:
    with (engine.begin() if connection is None else nullcontext(connection)) as conn:
        row = conn.execute(text(sql), params).mappings().first()
        return dict(row) if row is not None else None


def _many(sql: str, **params) -> list[dict]:
    with engine.connect() as conn:
        return [dict(row) for row in conn.execute(text(sql), params).mappings()]


def create_watchlist_item(topic: str, schedule_frequency: str, *,
                          next_run: datetime | None = None,
                          slack_webhook_ref: str | None = None) -> str:
    """Schedule the first run one interval from now unless a time is supplied."""
    item_id = str(uuid4())
    with engine.begin() as conn:
        conn.execute(text("""
            INSERT INTO insightforge.watchlist
                (watchlist_id, topic, schedule_frequency, next_run, slack_webhook_ref)
            VALUES (:id, :topic, :frequency,
                    COALESCE(:next_run, CURRENT_TIMESTAMP + CAST(:delay AS interval)), :ref)
        """), dict(id=item_id, topic=_topic(topic), frequency=schedule_frequency,
                   delay=_interval(schedule_frequency), next_run=_timestamp(next_run),
                   ref=_webhook_ref(slack_webhook_ref)))
    return item_id


def list_watchlist_items() -> list[dict]:
    return _many(f"SELECT {_FIELDS} FROM insightforge.watchlist ORDER BY created_at DESC, watchlist_id")


def get_watchlist_item(watchlist_id: str) -> dict | None:
    return _one(f"SELECT {_FIELDS} FROM insightforge.watchlist WHERE watchlist_id = :id",
                id=watchlist_id)


def get_slack_webhook_ref(watchlist_id: str, run_id: str) -> str | None:
    """Internal notification lookup only. Keep references out of public item fields."""
    row = _one("""
        SELECT slack_webhook_ref FROM insightforge.watchlist
        WHERE watchlist_id = :id AND last_successful_run_id = :run_id
    """, id=watchlist_id, run_id=run_id)
    return _webhook_ref(row["slack_webhook_ref"]) if row else None


def update_watchlist_item(watchlist_id: str, **changes) -> dict | None:
    """Partial update. Pass slack_webhook_ref=None to disconnect Slack.

    Returns None for a missing or claimed item. A new topic starts a fresh baseline.
    """
    allowed = {"topic", "schedule_frequency", "is_active", "next_run", "slack_webhook_ref"}
    if not changes or changes.keys() - allowed:
        raise ValueError("Expected one or more editable watchlist fields")
    if "is_active" in changes and not isinstance(changes["is_active"], bool):
        raise ValueError("is_active must be a boolean")
    if "next_run" in changes and changes["next_run"] is None:
        raise ValueError("next_run cannot be cleared")

    # Column names come exclusively from the allowlist. Values are always bound.
    if "topic" in changes:
        changes["topic"] = _topic(changes["topic"])
    if "slack_webhook_ref" in changes:
        changes["slack_webhook_ref"] = _webhook_ref(changes["slack_webhook_ref"])
    if "next_run" in changes:
        _timestamp(changes["next_run"])
    assignments = [f"{key} = :{key}" for key in changes]
    if "topic" in changes:
        assignments.append("last_successful_run_id = CASE WHEN topic = :topic THEN last_successful_run_id END")
    if "schedule_frequency" in changes:
        delay = _interval(changes["schedule_frequency"])
        if "next_run" not in changes:
            changes["delay"] = delay
            assignments.append("""next_run = CASE WHEN schedule_frequency = :schedule_frequency
                THEN next_run ELSE CURRENT_TIMESTAMP + CAST(:delay AS interval) END""")
    return _one(f"""
        UPDATE insightforge.watchlist SET {', '.join(assignments)}, updated_at = CURRENT_TIMESTAMP
        WHERE watchlist_id = :id AND claim_token IS NULL RETURNING {_FIELDS}
    """, id=watchlist_id, **changes)


def delete_watchlist_item(watchlist_id: str) -> bool:
    """Delete an idle item and its alerts. Running items cannot be deleted."""
    return _one("""
        DELETE FROM insightforge.watchlist WHERE watchlist_id = :id AND claim_token IS NULL
        RETURNING watchlist_id
    """, id=watchlist_id) is not None


def get_active_scheduled_items(*, due_only: bool = False) -> list[dict]:
    """List active, unclaimed items for registration or polling."""
    due = "AND next_run <= CURRENT_TIMESTAMP" if due_only else ""
    return _many(f"""
        SELECT {_FIELDS} FROM insightforge.watchlist
        WHERE is_active AND claim_token IS NULL {due} ORDER BY next_run, watchlist_id
    """)


def claim_execution(watchlist_id: str) -> str | None:
    """Return a private ownership token only to the worker winning the due run."""
    token = str(uuid4())
    claimed = _one("""
        UPDATE insightforge.watchlist
        SET claim_token = :token, claimed_at = CURRENT_TIMESTAMP, updated_at = CURRENT_TIMESTAMP
        WHERE watchlist_id = :id AND is_active AND next_run <= CURRENT_TIMESTAMP
          AND claim_token IS NULL
        RETURNING watchlist_id
    """, id=watchlist_id, token=token)
    return token if claimed else None


def release_execution(watchlist_id: str, claim_token: str) -> bool:
    """Abandon a claim without advancing the schedule. The item is due again.

    For crash recovery inspect claimed_at, confirm the worker and its research
    have stopped, then use the exact stored token to release the claim. Never
    expire a claim by age alone: a long-running job could still be alive.
    """
    return _one("""
        UPDATE insightforge.watchlist
        SET claim_token = NULL, claimed_at = NULL, updated_at = CURRENT_TIMESTAMP
        WHERE watchlist_id = :id AND claim_token = :token RETURNING watchlist_id
    """, id=watchlist_id, token=claim_token) is not None


def finish_execution(watchlist_id: str, claim_token: str, *,
                     successful_run_id: str | None = None, next_run: datetime | None = None,
                     connection=None) -> bool:
    """Record completion and release atomically. On failure omit successful_run_id.

    A stale token or a supplied run that is not COMPLETE returns False without
    changing anything. Only a successful execution replaces the comparison baseline.
    """
    return _one("""
        UPDATE insightforge.watchlist
        SET last_run = CURRENT_TIMESTAMP,
            -- Match APScheduler's fixed interval, coalescing overdue slots.
            next_run = COALESCE(:next_run, date_bin(
                CASE schedule_frequency WHEN 'daily' THEN INTERVAL '24 hours' ELSE INTERVAL '168 hours' END,
                CURRENT_TIMESTAMP, next_run) +
                CASE schedule_frequency WHEN 'daily' THEN INTERVAL '24 hours' ELSE INTERVAL '168 hours' END),
            last_successful_run_id = COALESCE(CAST(:run_id AS uuid), last_successful_run_id),
            claim_token = NULL, claimed_at = NULL, updated_at = CURRENT_TIMESTAMP
        WHERE watchlist_id = :id AND claim_token = :token
          AND (CAST(:run_id AS uuid) IS NULL OR EXISTS (
              SELECT 1 FROM insightforge.research_runs
              WHERE run_id = CAST(:run_id AS uuid) AND status = 'COMPLETE'))
        RETURNING watchlist_id
    """, id=watchlist_id, token=claim_token, run_id=successful_run_id,
        next_run=_timestamp(next_run), connection=connection) is not None


def create_alert(watchlist_id: str, previous_run_id: str, current_run_id: str, *,
                 added_findings: list, removed_findings: list, changed_findings: list,
                 connection=None) -> str | None:
    """Return None for an empty diff or an already alerted run."""
    findings = (added_findings, removed_findings, changed_findings)
    if not all(isinstance(value, list) for value in findings):
        raise ValueError("Findings must be lists")
    if not any(findings):
        return None
    alert_id = str(uuid4())
    inserted = _one("""
        INSERT INTO insightforge.watchlist_alerts
            (alert_id, watchlist_id, previous_run_id, current_run_id,
             added_findings, removed_findings, changed_findings)
        VALUES (:id, :item, :previous, :current,
                CAST(:added AS jsonb), CAST(:removed AS jsonb), CAST(:changed AS jsonb))
        ON CONFLICT (watchlist_id, current_run_id) DO NOTHING RETURNING alert_id
    """, id=alert_id, item=watchlist_id, previous=previous_run_id, current=current_run_id,
        added=json.dumps(added_findings), removed=json.dumps(removed_findings),
        changed=json.dumps(changed_findings), connection=connection)
    return alert_id if inserted else None


def get_alerts(watchlist_id: str | None = None, *, unread_only: bool = False) -> list[dict]:
    return _many("""
        SELECT alert_id, watchlist_id, previous_run_id, current_run_id,
               added_findings, removed_findings, changed_findings, is_read, created_at
        FROM insightforge.watchlist_alerts
        WHERE (CAST(:id AS uuid) IS NULL OR watchlist_id = CAST(:id AS uuid))
          AND (NOT :unread OR NOT is_read)
        ORDER BY created_at DESC, alert_id
    """, id=watchlist_id, unread=unread_only)


def mark_alert_as_read(alert_id: str) -> bool:
    return _one("""
        UPDATE insightforge.watchlist_alerts SET is_read = TRUE
        WHERE alert_id = :id RETURNING alert_id
    """, id=alert_id) is not None
