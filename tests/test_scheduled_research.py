import asyncio
from datetime import datetime, timedelta, timezone

from watchlist_store import create_watchlist_item
from scheduler import start_scheduler, stop_scheduler


async def main():

    watchlist_id = create_watchlist_item(
        topic="International student retention trends in Australia",
        schedule_frequency="weekly",
        next_run=datetime.now(timezone.utc)
        + timedelta(seconds=10)
    )

    print("Test watchlist ID:", watchlist_id)

    start_scheduler()

    try:
        await asyncio.Event().wait()
    finally:
        stop_scheduler()


if __name__ == "__main__":
    asyncio.run(main())