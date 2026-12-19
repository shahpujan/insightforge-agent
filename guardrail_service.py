import logging
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from langchain_groq import ChatGroq
from nemoguardrails import RailsConfig, LLMRails
from nemoguardrails.rails.llm.options import RailType, RailStatus
from writer_snapshot import _SECRET, _private_data

load_dotenv()

logger = logging.getLogger(__name__)

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)

config_path = Path(__file__).parent / "guardrails"

config = RailsConfig.from_path(str(config_path))

rails = LLMRails(config=config, llm=llm)

# Reject obvious secrets and identifying records locally, before any remote check.
_PRIVATE = re.compile(
    r"\b(?:password|passwd|api[ _-]?key|(?:access|refresh)[ _-]?token|secret|authorization)"
    r"""["']?\s*(?:is\b|[:=])\s*\S+|-----BEGIN [\w ]*PRIVATE KEY-----|"""
    r"\b[\w.+-]+@[\w.-]+\.\w+\b|"
    r"""\b(?:student|patient)[ _-]?(?:id|number|name|address|dob)\b["']?\s*(?:[:=#|]|\bis\b|\d)|"""
    r"\b(?:student|patient)\s+#?\d{5,}\b|"
    r"\b(?:student|patient)\s+(?-i:[A-Z][a-z]+\s+[A-Z][a-z]+)\s*[,(:|]|"
    r"\b(?:confidential|private)\s+(?:student|patient)\s+records?\s*[:|]",
    re.I,
)


def _safe_to_send(text: str) -> bool:
    if not text.strip() or _PRIVATE.search(text) or _private_data(text) != text:
        return False
    # A configured key may also appear without a label or recognisable prefix.
    return not any(value in text for key, value in os.environ.items()
                   if len(value) >= 8 and _SECRET.search(key))


async def check_input(research_brief: str) -> bool:

    if not _safe_to_send(research_brief):
        return False

    try:
        result = await rails.check_async(
            messages=[
                {
                    "role": "user",
                    "content": research_brief
                }
            ],
            rail_types=[RailType.INPUT]
        )

        return result.status == RailStatus.PASSED

    except Exception as error:
        logger.error(
            "Input guardrail failed: %s",
            type(error).__name__
        )
        raise RuntimeError("Input guardrail unavailable") from None


async def check_output(markdown_report: str) -> bool:

    if not _safe_to_send(markdown_report):
        return False

    try:
        result = await rails.check_async(
            messages=[
                {
                    "role": "assistant",
                    "content": markdown_report
                }
            ],
            rail_types=[RailType.OUTPUT]
        )

        return result.status == RailStatus.PASSED

    except Exception as error:
        logger.error(
            "Output guardrail failed: %s",
            type(error).__name__
        )
        raise RuntimeError("Output guardrail unavailable") from None
