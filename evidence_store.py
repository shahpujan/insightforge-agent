"""Resolve InsightForge chunk references to full text in Qdrant.

Pass the same QdrantClient used by the retriever; do not open a second
local client on the same storage directory while the first is active.
"""

from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient

from vector_store import HYBRID_COLLECTION


def get_chunks_by_ids(
    chunk_ids: list[str],
    client: QdrantClient,
    collection_name: str = HYBRID_COLLECTION,
) -> dict:
    """Fetch full chunk text by logical chunk ID, preserving input order.

    Returns {"chunks": [...], "missing_chunk_ids": [...]}.
    The chunk IDs are those in document metadata, not Qdrant point UUIDs.
    """
    unique_ids = list(dict.fromkeys(chunk_ids))
    if not unique_ids:
        return {"chunks": [], "missing_chunk_ids": []}

    point_ids = [str(uuid5(NAMESPACE_URL, chunk_id)) for chunk_id in unique_ids]
    points = client.retrieve(
        collection_name=collection_name,
        ids=point_ids,
        with_payload=True,
        with_vectors=False,
    )
    points_by_id = {str(point.id): point for point in points}

    chunks = []
    missing = []
    for chunk_id, point_id in zip(unique_ids, point_ids):
        point = points_by_id.get(point_id)
        if point is None:
            missing.append(chunk_id)
            continue

        payload = point.payload or {}
        metadata = payload.get("metadata") or {}
        # LangChain QdrantVectorStore saves Document.page_content under 'page_content'.
        chunks.append(
            {
                "chunk_id": chunk_id,
                "text": payload.get("page_content", ""),
                "source": metadata.get("source_filename"),
                "page": metadata.get("page_number"),
                "section": metadata.get("section_heading"),
            }
        )

    return {"chunks": chunks, "missing_chunk_ids": missing}

if __name__ == "__main__":
    from qdrant_client import QdrantClient
    from vector_store import QDRANT_PATH

    client = QdrantClient(path=QDRANT_PATH)

    try:
        result = get_chunks_by_ids(
            chunk_ids=["7a22ddb8de85c184","64ac235acc981e50"],
            client=client,
        )

        for chunk in result["chunks"]:
            print("\nChunk ID:", chunk["chunk_id"])
            print("Source:", chunk["source"])
            print("Page:", chunk["page"])
            print("Section:", chunk["section"])
            print("Text:", chunk["text"])
            print("-" * 50)

        print("Missing IDs:", result["missing_chunk_ids"])
    finally:
        client.close()
