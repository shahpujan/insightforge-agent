
"""Qdrant storage and semantic search for InsightForge entities."""

import os
import uuid
from functools import lru_cache
from pathlib import Path
from threading import RLock

from dotenv import load_dotenv
from qdrant_client import QdrantClient, models
from sentence_transformers import SentenceTransformer

from vector_store import QDRANT_PATH

load_dotenv()

ENTITY_COLLECTION = "insightforge_entities"

EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)


@lru_cache(maxsize=1)
def get_embedding_model():
    """Load the embedding model once."""
    return SentenceTransformer(EMBEDDING_MODEL)


# Previous implementation:
# @lru_cache(maxsize=1)
# def get_qdrant_client():
#     return QdrantClient(path=QDRANT_PATH)
# lru_cache can execute its factory twice on concurrent cache misses.
_client_lock = RLock()
_qdrant_client = None


def get_qdrant_client():
    """One process-owned client; tools borrow it and must not close it."""
    global _qdrant_client
    with _client_lock:
        if _qdrant_client is None:
            path = Path(__file__).resolve().parent / QDRANT_PATH
            _qdrant_client = QdrantClient(path=str(path))
        return _qdrant_client


def close_qdrant_client():
    """Application shutdown only: call after all worker tasks have joined."""
    # Previous: get_qdrant_client.cache_info()/cache_clear() managed ownership.
    global _qdrant_client
    with _client_lock:
        if _qdrant_client is not None:
            _qdrant_client.close()
            _qdrant_client = None


def ensure_entity_collection():
    """Create the entity collection if it does not exist."""

    client = get_qdrant_client()
    embedding_model = get_embedding_model()

    vector_size = embedding_model.get_sentence_embedding_dimension()

    if not client.collection_exists(ENTITY_COLLECTION):
        client.create_collection(
            collection_name=ENTITY_COLLECTION,
            vectors_config=models.VectorParams(
                size=vector_size,
                distance=models.Distance.COSINE,
            ),
        )

    return client


def store_entities(
    source_id: str,
    entities: list[dict],
    *,
    graph_id: str | None = None,
    source_url: str | None = None,
    relationships: list[dict] | None = None,
) -> dict:
    """Embed and store extracted entities in Qdrant."""

    if not entities:
        return {"status": "success", "stored_count": 0}

    client = ensure_entity_collection()
    embedding_model = get_embedding_model()

    points = []
    texts = []

    for index, entity in enumerate(entities):
        name = str(entity.get("name", "")).strip()

        if not name:
            continue

        entity_type = str(entity.get("type", "unknown"))

        description = " ".join(
            f"{key}: {value}"
            for key, value in entity.items()
            if key not in {"id", "source_id"}
            and value is not None
        )

        entity_id = str(entity.get("id") or f"entity_{index}")

        point_id = str(
            uuid.uuid5(
                uuid.NAMESPACE_URL,
                (
                    f"{source_id}:{graph_id}:{entity_id}"
                    if graph_id
                    else f"{source_id}:{entity_id}"
                ),
            )
        )

        texts.append(description)

        points.append({
            "id": point_id,
            "payload": {
                **entity,
                "entity_id": entity_id,
                "source_id": source_id,
                "name": name,
                "type": entity_type,
                "search_text": description,
                "description": entity.get("description") or description,
                "graph_id": graph_id,
                "source_url": source_url or entity.get("source_url"),
                "relationships": [
                    relationship
                    for relationship in (relationships or [])
                    if any(
                        str(relationship.get(key, "")) in {entity_id, name}
                        for key in (
                            "source",
                            "target",
                            "source_id",
                            "target_id",
                            "subject",
                            "object",
                        )
                    )
                ],
            },
        })

    if not points:
        return {"status": "success", "stored_count": 0}

    embeddings = embedding_model.encode(
        texts,
        normalize_embeddings=True,
    )

    qdrant_points = [
        models.PointStruct(
            id=point["id"],
            vector=embedding.tolist(),
            payload=point["payload"],
        )
        for point, embedding in zip(points, embeddings)
    ]

    client.upsert(
        collection_name=ENTITY_COLLECTION,
        points=qdrant_points,
        wait=True,
    )

    return {
        "status": "success",
        "stored_count": len(qdrant_points),
        "collection": ENTITY_COLLECTION,
    }


def search_entities(
    query: str,
    limit: int = 5,
    source_id: str | None = None,
) -> list[dict]:
    """Search stored entities using semantic similarity."""

    client = ensure_entity_collection()
    embedding_model = get_embedding_model()

    query_vector = embedding_model.encode(
        query,
        normalize_embeddings=True,
    ).tolist()

    query_filter = None

    if source_id:
        query_filter = models.Filter(
            must=[
                models.FieldCondition(
                    key="source_id",
                    match=models.MatchValue(value=source_id),
                )
            ]
        )

    results = client.query_points(
        collection_name=ENTITY_COLLECTION,
        query=query_vector,
        query_filter=query_filter,
        limit=limit,
        with_payload=True,
    ).points

    return [
        {
            "score": round(result.score, 4),
            **(result.payload or {}),
        }
        for result in results
    ]


def iter_entity_candidates(source_id: str):
    """Yield entity payloads from other sources."""

    client = get_qdrant_client()

    if not client.collection_exists(ENTITY_COLLECTION):
        return

    offset = None

    while True:
        points, offset = client.scroll(
            collection_name=ENTITY_COLLECTION,
            scroll_filter=models.Filter(
                must_not=[
                    models.FieldCondition(
                        key="source_id",
                        match=models.MatchValue(value=source_id),
                    )
                ]
            ),
            offset=offset,
            limit=100,
            with_payload=True,
            with_vectors=False,
        )

        for point in points:
            yield point.payload or {}

        if offset is None:
            break
