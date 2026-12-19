import os
import logging
from urllib.parse import urlsplit

import httpx

logger = logging.getLogger(__name__)

# HTTPX logs the full request URL at INFO, including Slack's secret path.
logging.getLogger("httpx").addFilter(
    lambda record: "hooks.slack.com" not in record.getMessage().lower()
)


async def send_slack_notification(
    webhook_ref: str,
    topic: str,
    change_summary: dict
) -> bool:

    webhook_url = os.getenv(webhook_ref)

    if not webhook_url:
        logger.warning("Slack webhook is not configured")
        return False

    # Validate the webhook destination
    try:
        parsed = urlsplit(webhook_url)

        if (
            parsed.scheme != "https"
            or parsed.netloc != "hooks.slack.com"
            or not parsed.path.startswith("/services/")
            or parsed.query
            or parsed.fragment
        ):
            logger.warning("Invalid Slack webhook destination")
            return False

    except ValueError:
        return False

    payload = {
        "text": (
            f"InsightForge AI - Research Alert\n"
            f"Topic: {topic}"
        )
    }

    sections = {
        "added_findings": "Added Findings",
        "removed_findings": "Removed Findings",
        "changed_findings": "Changed Findings"
    }

    for key, heading in sections.items():

        findings = change_summary.get(key, [])

        if findings:
            payload["text"] += f"\n\n{heading}:"

            for finding in findings:
                payload["text"] += f"\n• {finding}"

    # Prevent untrusted content from creating Slack mentions or links
    payload["text"] = (
        payload["text"]
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )

    payload["mrkdwn"] = False

    try:
        async with httpx.AsyncClient(
            timeout=10.0,
            follow_redirects=False
        ) as client:

            response = await client.post(
                webhook_url,
                json=payload
            )

            response.raise_for_status()

            if response.text.strip() != "ok":
                logger.warning("Unexpected Slack response")
                return False

        logger.info("Slack notification delivered")
        return True

    except httpx.HTTPError as error:

        logger.error(
            "Slack notification failed: %s",
            type(error).__name__
        )

        return False
