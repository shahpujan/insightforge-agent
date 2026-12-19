
"""Read saved InsightForge evidence using source IDs."""

import json
import re
from pathlib import Path

from entity_store import get_qdrant_client
from evidence_store import get_chunks_by_ids
from vector_store import (
    QDRANT_PATH,
    HYBRID_COLLECTION,
    DENSE_COLLECTION,
)


BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "data" / "web_evidence"
GRAPH_DIR = BASE_DIR / "data" / "entities"
REPORT_DIR = BASE_DIR / "data" / "reports"
QDRANT_DIR = BASE_DIR / QDRANT_PATH
SQL_DIR = BASE_DIR / "data" / "sql_evidence"


def _read_json(directory: Path, source_id: str):
    """Read one saved JSON record."""

    path = directory / f"{source_id}.json"
    # IDs are validated below; also prevent an evidence symlink escaping its store.
    if not path.resolve().is_relative_to(directory.resolve()):
        raise ValueError("Evidence path escapes its store")

    if not path.is_file():
        return None

    with path.open(encoding="utf-8") as file:
        return json.load(file)


def _read_pdf_chunk(source_id: str):
    """Read one PDF chunk using the shared Qdrant client."""

    client = get_qdrant_client()

    for collection in (HYBRID_COLLECTION, DENSE_COLLECTION):

        if not client.collection_exists(collection):
            continue

        result = get_chunks_by_ids(
            chunk_ids=[source_id],
            client=client,
            collection_name=collection,
        )

        if result["chunks"]:
            chunk = result["chunks"][0]

            if not chunk.get("text"):
                raise ValueError("PDF chunk has no text")

            return {
                "source_id": source_id,
                "source_type": "pdf_chunk",
                "content": chunk["text"],
                "metadata": {
                    "source": chunk["source"],
                    "page": chunk["page"],
                    "section": chunk["section"],
                    "collection": collection,
                },
                "status": "success",
            }

    return None


def read_source(source_id: str) -> dict:
    """Retrieve saved evidence by source ID."""

    result = {
        "source_id": source_id,
        "source_type": None,
        "content": None,
        "metadata": {},
        "status": "not_found",
    }

    if not isinstance(source_id, str):
        return {**result, "status": "invalid"}

    # A prior report is one stored source. Preserve provenance without fetching
    # its underlying web, database or PDF evidence as additional sources.
    if source_id.startswith("report_"):
        from uuid import UUID
        from research_store import get_research_status

        report_id = source_id.removeprefix("report_")
        try:
            if str(UUID(report_id)) != report_id:
                return {**result, "status": "invalid"}
        except ValueError:
            return {**result, "status": "invalid"}
        run = get_research_status(report_id)
        if not run or run["status"] != "COMPLETE":
            return result
        report = _read_json(REPORT_DIR, report_id)
        if not report or report.get("run_id") != report_id or not report.get("markdown_report"):
            return result
        return {**result, "status": "success", "source_type": "prior_report",
                "content": report["markdown_report"],
                "metadata": {"run_id": report_id, "title": report["research_brief"],
                             "filename": "Prior report: " + report["research_brief"],
                             "underlying_source_ids": report.get("source_ids", [])}}

    if re.fullmatch(r"[0-9a-f]{32}", source_id):

        try:
            # 1. SQL evidence
            sql = _read_json(SQL_DIR, source_id)

            if sql is not None:
                if (
                    sql.get("source_id") != source_id
                    or not isinstance(sql.get("rows"), list)
                ):
                    raise ValueError("Invalid SQL evidence")

                return {
                    **result,
                    "source_type": "database",
                    "content": sql["rows"],
                    "metadata": {
                        "query": sql["query"],
                        "row_count": sql["row_count"],
                        "retrieved_at": sql["retrieved_at"],
                    },
                    "status": "success",
                }

            # 2. Web evidence
            web = _read_json(WEB_DIR, source_id)

            if web is not None:
                if (
                    web.get("source_id") != source_id
                    or not isinstance(web.get("body_text"), str)
                ):
                    raise ValueError("Invalid web evidence")

                return {
                    **result,
                    "source_type": "web",
                    "content": web["body_text"],
                    # New credibility fields pass through as saved metadata.
                    # No rescoring here, and no default scores for SQL or PDFs.
                    "metadata": {
                        k: v for k, v in web.items()
                        if k not in ("source_id", "body_text")
                    },
                    "status": "success",
                }

            # 3. Entity graph evidence
            graph = _read_json(GRAPH_DIR, source_id)

            if graph is not None:
                if graph.get("graph_id") != source_id:
                    raise ValueError("Invalid graph evidence")

                return {
                    **result,
                    "source_type": "entity_graph",
                    "content": {
                        k: graph[k]
                        for k in ("entities", "relationships", "claims")
                        if k in graph
                    },
                    # Preserve provenance without loading the input document.
                    "metadata": {"graph_id": source_id, "source_id": graph.get("source_id")},
                    "status": "success",
                }

        except Exception as exc:
            return {
                **result,
                "status": "error",
                "message": str(exc),
            }

    # 4. PDF evidence
    elif re.fullmatch(r"[0-9a-f]{16}", source_id):

        try:
            pdf = _read_pdf_chunk(source_id)

            if pdf is not None:
                return pdf

        except Exception as exc:
            return {
                **result,
                "status": "error",
                "message": str(exc),
            }

    else:
        return {**result, "status": "invalid"}

    return result


def source_exists(source_id: str) -> bool:
    """Check whether saved evidence can be retrieved."""

    return read_source(source_id)["status"] == "success"
