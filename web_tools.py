
"""InsightForge Web Search Agent tools ."""

import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.tools import tool
from tavily import TavilyClient
from credibility import assess_credibility
from source_policy import require_source

load_dotenv()

EVIDENCE_DIR = Path(__file__).resolve().parent / "data" / "web_evidence"
EVIDENCE_DIR.mkdir(parents=True, exist_ok=True)

# New: retain provider metadata by URL without changing the search tool response.
_search_metadata: dict[str, dict] = {}


def get_tavily_client():
    """Create Tavily client using the API key."""
    return TavilyClient(
        api_key=os.environ["TAVILY_API_KEY"]
    )


@tool
def search_web(query: str) -> dict:
    """Search the web for relevant research reports and articles."""

    require_source("web_search")
    client = get_tavily_client()

    response = client.search(
        query=query,
        search_depth="basic",
        max_results=5,
        # New: request optional provider dates; never substitute retrieval time.
        include_published_date=True,
    )

    for item in response.get("results", []):
        if item.get("url"):
            _search_metadata[item["url"]] = {
                "title": item.get("title"), "published_date": item.get("published_date"),
                "author": item.get("author") or item.get("byline"),
            }

    return {
        "results": [
            {
                "title": item.get("title", ""),
                "url": item.get("url", ""),
                "snippet": item.get("content", ""),
            }
            for item in response.get("results", [])
        ]
    }


# @tool
# def fetch_article(url: str) -> dict:
#     """Extract article content from a public web URL."""

#     client = get_tavily_client()

#     response = client.extract(
#         urls=[url],
#     )

#     results = response.get("results", [])

#     if not results:
#         return {
#             "url": url,
#             "status": "unavailable",
#         }

#     article = results[0]

#     return {
#         "url": url,
#         "body_text": article.get("raw_content", ""),
#         "status": "success",
#     }

def save_web_source(
    url: str,
    title: str,
    body_text: str,
    *,
    published_date=None,
    author=None,
    metadata_provenance=None,
) -> dict:
    """Store original extracted content without LLM rewriting."""

    source_id = uuid.uuid4().hex

    source = {
        "source_id": source_id,
        "url": url,
        "title": title,
        "body_text": body_text,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        # New: only supplied metadata is persisted; unavailable values stay null.
        "published_date": published_date,
        "author": author,
        "metadata_provenance": metadata_provenance or {},
        **assess_credibility(url, published_date, author),
    }

    output_path = EVIDENCE_DIR / f"{source_id}.json"

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(source, file, indent=2, ensure_ascii=False)

    return {
        "source_id": source_id,
        "title": title,
        "url": url,
        "status": "saved",
    }

_fetched_articles: dict[str, dict] = {}

@tool
def fetch_article(url: str) -> dict:
    """
    Extract an article from a public HTTP/HTTPS URL and save it
    to the research evidence store.

    Use this tool after search_web has returned an article URL.

    Args:
        url: The full article URL from search_web results.
             Must be an HTTP/HTTPS URL, NOT a source_id.

    Returns:
        A dictionary containing the saved source reference,
        or an unavailable/error status.

    Important:
        source_id is an evidence identifier returned after saving.
        Never pass source_id instead of url.

        Previously fetched articles return the existing
        evidence reference without fetching again.
    """

    # Check before cache access as well as external requests.
    require_source("web_search")
    # NEW: Check for duplicate URLs
    url = url.strip()

    if url in _fetched_articles:
        return {
            **_fetched_articles[url],
            "cached": True,
        }

    client = get_tavily_client()

    try:
        # Previous: client.extract(urls=[url]); optional dates were not requested.
        response = client.extract(urls=[url], include_published_date=True)
        results = response.get("results", [])

        if not results:
            return {"url": url, "status": "unavailable"}

        article = results[0]
        body_text = article.get("raw_content", "")

        if not body_text.strip():
            return {"url": url, "status": "unavailable"}

        # New: use explicit article fields, falling back to this URL's search
        # metadata. Do not guess a byline/date from article prose or a URL year.
        search_metadata = _search_metadata.get(article.get("url") or url, {})
        published_date = article.get("published_date") or search_metadata.get("published_date")
        author = article.get("author") or article.get("byline") or search_metadata.get("author")
        provenance = {
            "published_date": ("tavily_extract_estimated_published_or_updated" if article.get("published_date")
                               else "tavily_search_estimated_published_or_updated") if published_date else None,
            "author": ("tavily_extract" if article.get("author") or article.get("byline")
                       else "tavily_search") if author else None,
        }
        source = save_web_source(
            url=article.get("url", url),
            title=article.get("title") or search_metadata.get("title") or url,
            body_text=body_text,
            published_date=published_date,
            author=author,
            metadata_provenance=provenance,
        )

        # NEW: Store the evidence reference in the cache
        _fetched_articles[url] = source

        return source

    except Exception as error:
        return {
            "url": url,
            "status": "error",
            "error": str(error),
        }

def refetch_article(url: str) -> str:
    """Retrieve fresh article content for fact verification."""

    client = get_tavily_client()

    response = client.extract(urls=[url])

    for article in response.get("results", []):
        content = article.get("raw_content") or ""

        if article.get("url") == url and content.strip():
            return content

    raise ValueError(
        f"Unable to re-fetch article: {url}"
    )    

