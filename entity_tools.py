
"""Tools for InsightForge Entity Extractor Agent."""

import json
import uuid
from pathlib import Path

from langchain_core.tools import tool
from source_resolver import read_source as resolve_source
from source_policy import DERIVED_EVIDENCE, require_source

BASE_DIR = Path(__file__).resolve().parent
WEB_EVIDENCE_DIR = BASE_DIR / "data" / "web_evidence"
ENTITY_DIR = BASE_DIR / "data" / "entities"

ENTITY_DIR.mkdir(parents=True, exist_ok=True)


# @tool
# def read_source(source_id: str) -> dict:
#     """Read previously saved web evidence using its source ID."""

#     try:
#         uuid.UUID(hex=source_id)
#     except ValueError:
#         return {"status": "error", "message": "Invalid source ID"}

#     path = WEB_EVIDENCE_DIR / f"{source_id}.json"

#     if not path.exists():
#         return {
#             "status": "not_found",
#             "source_id": source_id,
#         }

#     with path.open("r", encoding="utf-8") as file:
#         source = json.load(file)

#     return {
#         "status": "success",
#         "source_id": source_id,
#         "title": source.get("title"),
#         "url": source.get("url"),
#         "body_text": source.get("body_text", "")[:20000],
#     }

def _resolve_evidence(source_id, allowed_ids):
    # A mistyped ID should not abort extraction for the remaining sources.
    # Reject it before storage access and return only the run's authorized IDs.
    if allowed_ids is not None and source_id not in allowed_ids:
        return {"status": "error", "message": "Use an exact source ID from this run.",
                "allowed_source_ids": list(allowed_ids)}
    return resolve_source(source_id)


@tool
def read_source(source_id: str) -> dict:
    """
    Read previously collected research evidence using its
    exact source ID.

    Supports web evidence, SQL evidence and PDF chunks.
    """

    source = _resolve_evidence(source_id, require_source(DERIVED_EVIDENCE))

    if source.get("status") != "success":
        return source

    # Previously returned entire documents. Bound specialist context explicitly;
    # the resolver still serves the complete persisted original to other callers.
    content = source.get("content")
    text = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False)
    truncated = len(text) > 6000
    return {
        "status": "success",
        "source_id": source_id,
        "source_type": source.get("source_type"),
        "content": text[:6000] if truncated else content,
        "truncated": truncated,
        "metadata": source.get("metadata", {}),
    }


@tool
def save_entity_graph(
    source_id: str,
    entities: list[dict],
    relationships: list[dict],
    claims: list[dict] | None = None,
) -> dict:
    """Save extracted entities, relationships and claims as JSON."""
    # NEW: Validate evidence using the unified source resolver.
    allowed_ids = require_source(DERIVED_EVIDENCE)
    source = _resolve_evidence(source_id, allowed_ids)

    if source.get("status") != "success":
        return {
            "status": "error",
            "source_id": source_id,
            "message": "Source evidence could not be resolved",
            **({"allowed_source_ids": list(allowed_ids)} if allowed_ids is not None else {}),
            "source_status": source.get("status"),
        }

    metadata = source.get("metadata", {})
    

    graph_id = uuid.uuid4().hex

    # Claims are optional to preserve existing tool calls.
    claims = claims if claims is not None else []

    graph = {
        "graph_id": graph_id,
        "source_id": source_id,
        "entities": entities,
        "relationships": relationships,
        "claims": claims,
    }

    output_path = ENTITY_DIR / f"{graph_id}.json"

    # Save JSON first, before attempting Qdrant indexing.
    try:
        with output_path.open("w", encoding="utf-8") as file:
            json.dump(graph, file, indent=2, ensure_ascii=False)
    except (OSError, TypeError, ValueError) as error:
        return {
            "status": "error",
            "graph_id": graph_id,
            "source_id": source_id,
            "json_persistence": {
                "status": "error",
                "message": str(error),
            },
            "qdrant_indexing": {
                "status": "skipped",
                "reason": "JSON persistence failed",
            },
        }

    # Keep existing Qdrant indexing logic unchanged.
    try:
        from entity_store import store_entities

        # with source_path.open("r", encoding="utf-8") as file:
        #     source = json.load(file)
        
        qdrant_status = store_entities(
            source_id,
            entities,
            graph_id=graph_id,
            # Previous: source.get("url"); unified resolver puts URL in metadata.
            source_url=metadata.get("url"),  # SQL and PDF correctly have no URL.
            relationships=relationships,
        )

    except Exception as error:
        qdrant_status = {
            "status": "error",
            "message": str(error),
            "retryable": True,
        }

  
    # Detect contradictions after JSON saving and Qdrant indexing.
    try:
        from contradiction_detector import (
            load_saved_claims,
            find_contradictions,
        )

        # Restricted runs compare their graphs together in Synthesis, never
        # expose historical claims from unrelated runs to the extraction agent.
        all_claims = load_saved_claims(ENTITY_DIR) if allowed_ids is None else claims
        conflicts = find_contradictions(all_claims)

        contradiction_status = {
            "status": "success",
            "conflicts": conflicts,
            "conflict_count": len(conflicts),
        }

    except Exception as error:
        contradiction_status = {
            "status": "error",
            "message": str(error),
            "conflicts": [],
        }

    # Return only after all processing is complete.
    return {
        "status": "saved",
        "json_persistence": {
            "status": "saved",
            "path": str(output_path),
        },
        "qdrant_indexing": qdrant_status,
        "contradiction_detection": contradiction_status,
        "graph_id": graph_id,
        "source_id": source_id,
        "entity_count": len(entities),
        "relationship_count": len(relationships),
        "claim_count": len(claims),
    }
