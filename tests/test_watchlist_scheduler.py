import asyncio

from scheduler import (
    scheduler,
    start_scheduler,
    stop_scheduler
)


async def main():

    start_scheduler()

    jobs = scheduler.get_jobs()

    print(f"Total scheduled jobs: {len(jobs)}")

    for job in jobs:
        print("Job ID:", job.id)
        print("Function:", job.func.__name__)
        print("Trigger:", job.trigger)
        print("Next run:", job.next_run_time)
        print("--------------------")

    stop_scheduler()


if __name__ == "__main__":
    asyncio.run(main())