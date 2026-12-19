"""Compare completed watchlist reports before advancing the successful baseline."""

import asyncio
import logging

from slack_service import send_slack_notification
from source_resolver import read_source
from watchlist_store import create_alert, engine, finish_execution, get_slack_webhook_ref

logger = logging.getLogger(__name__)


def _load_report(run_id: str, topic: str) -> dict:
    # The resolver checks COMPLETE, the persisted file and its embedded run ID.
    source = read_source(f"report_{run_id}")
    if source["status"] != "success" or not source["content"].strip():
        raise ValueError("Completed watchlist report unavailable")
    brief = source["metadata"]["title"]
    if brief.strip().casefold() != topic.strip().casefold():
        raise ValueError("Watchlist report topic mismatch")
    return {"research_brief": brief, "markdown_report": source["content"]}


def process_completed_run(watchlist_id: str, claim_token: str, topic: str,
                          previous_run_id: str | None, current_run_id: str) -> None:
    current = _load_report(current_run_id, topic)
    findings = None
    if previous_run_id:
        from diff_agent import DiffResult, diff_reports

        previous = _load_report(previous_run_id, topic)
        findings = DiffResult.model_validate(diff_reports(previous, current)).model_dump()

    # No database transaction is held while reading reports or calling the model.
    alert = None
    with engine.begin() as connection:
        if findings is not None and any(findings.values()):
            alert = create_alert(watchlist_id, previous_run_id, current_run_id,
                                 **findings, connection=connection)
            if not alert:
                raise RuntimeError("Watchlist alert was not inserted")

        if not finish_execution(watchlist_id, claim_token, successful_run_id=current_run_id,
                                connection=connection):
            # Roll back any alert if ownership was lost or the run is no longer complete.
            raise RuntimeError("Watchlist baseline was not updated")

    # The scheduler runs this function in a worker thread. Notify only after commit.
    if alert:
        try:
            ref = get_slack_webhook_ref(watchlist_id, current_run_id)
            if ref:
                asyncio.run(send_slack_notification(ref, topic, findings))
        except Exception:
            # Delivery is best effort. Never log provider errors containing webhook URLs.
            logger.warning("Slack notification unavailable for watchlist %s", watchlist_id)
