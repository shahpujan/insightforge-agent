import asyncio
import logging

from apscheduler.schedulers.asyncio import AsyncIOScheduler

from workflow import workflow
from watchlist_service import process_completed_run
from watchlist_store import (
    get_watchlist_item,
    get_active_scheduled_items,
    claim_execution,
    finish_execution,
    release_execution,
)

scheduler = AsyncIOScheduler(timezone="UTC")
logger = logging.getLogger(__name__)

async def run_watchlist_item(watchlist_id: str):

    claim_token = claim_execution(watchlist_id)

    if not claim_token:
        return

    try:
        # Read after winning the claim so the topic and baseline cannot change underneath us.
        item = get_watchlist_item(watchlist_id)
        if not item or not item["is_active"]:
            return
        previous = item.get("last_successful_run_id")
        result = await workflow.ainvoke({
            "research_brief": item["topic"],
            "status": "PLANNING",
            "source_ids": [],
            "writer_attempts": 0
        })

        if result["status"] == "COMPLETE":
            await asyncio.to_thread(process_completed_run, watchlist_id, claim_token,
                                    item["topic"], str(previous) if previous else None, result["run_id"])
        else:
            logger.warning("Watchlist %s stopped with status %s", watchlist_id, result["status"])
            finish_execution(watchlist_id, claim_token)

    except (Exception, asyncio.CancelledError) as exc:
        logger.error("Watchlist %s failed (%s)", watchlist_id, type(exc).__name__)
        finish_execution(watchlist_id, claim_token)
        if isinstance(exc, asyncio.CancelledError):
            raise
        raise RuntimeError("Watchlist execution failed") from None
    finally:
        release_execution(watchlist_id, claim_token)


def register_watchlist_job(item: dict):

    days = {
        "daily": 1,
        "weekly": 7
    }[item["schedule_frequency"]]

    scheduler.add_job(
        run_watchlist_item,
        trigger="interval",
        days=days,
        id=str(item["watchlist_id"]),
        args=[str(item["watchlist_id"])],
        next_run_time=item["next_run"],
        replace_existing=True,
        max_instances=1,
        coalesce=True,
        misfire_grace_time=None
    )
def remove_watchlist_job(watchlist_id: str):
        job_id = str(watchlist_id)

        if scheduler.get_job(job_id):
            scheduler.remove_job(job_id)

def start_scheduler():
        items = get_active_scheduled_items()
        for item in items:
             register_watchlist_job(item)
        scheduler.start()
        print("Watchlist scheduler started")


def stop_scheduler():

    if scheduler.running:
        scheduler.shutdown(wait=False)
