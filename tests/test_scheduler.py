import asyncio
from datetime import datetime, timedelta, timezone

from apscheduler.schedulers.asyncio import AsyncIOScheduler


async def sample_job():
    print("Scheduled job executed successfully!")


async def main():

    scheduler = AsyncIOScheduler(timezone="UTC")

    scheduler.add_job(
        sample_job,
        trigger="date",
        run_date=datetime.now(timezone.utc)
        + timedelta(seconds=5)
    )

    scheduler.start()

    print("Waiting for scheduled job...")

    await asyncio.sleep(7)

    scheduler.shutdown()


if __name__ == "__main__":
    asyncio.run(main())