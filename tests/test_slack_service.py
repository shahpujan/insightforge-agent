import asyncio
from dotenv import load_dotenv
from slack_service import send_slack_notification

load_dotenv()


async def main():

    change_summary = {
        "added_findings": [
            "A new student mentoring program was introduced."
        ],
        "removed_findings": [
            "The previous scholarship program was discontinued."
        ],
        "changed_findings": [
            "Student retention increased from 82% to 85%."
        ]
    }

    result = await send_slack_notification(
        webhook_ref="INSIGHTFORGE_SLACK_WEBHOOK",
        topic="Student Retention Analysis",
        change_summary=change_summary
    )

    print("Notification delivered:", result)


if __name__ == "__main__":
    asyncio.run(main())