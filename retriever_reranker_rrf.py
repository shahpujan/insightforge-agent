"""InsightForge Document Reader: compare dense, hybrid, and reranked retrieval.

Run from the project directory after populating collections with vector_store.py.
"""

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore, RetrievalMode, FastEmbedSparse
from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchAny
from sentence_transformers import CrossEncoder

from vector_store import (
    QDRANT_PATH,
    DENSE_COLLECTION,
    HYBRID_COLLECTION,
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    EMBEDDING_MODEL,
    SPARSE_MODEL,
)

# Switches for retrieval experiments. Final pipeline: both True.
USE_HYBRID = True
USE_RERANKER = True

# Keep the existing models unchanged.
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
CANDIDATE_K = 20
FINAL_K = 8


def get_vector_store(client, embeddings, sparse_embeddings=None):
    """Connect to an existing collection; never ingest or recreate collections."""
    if USE_HYBRID:
        if sparse_embeddings is None:
            raise ValueError("Hybrid mode requires sparse_embeddings")
        return QdrantVectorStore(
            client=client,
            collection_name=HYBRID_COLLECTION,
            embedding=embeddings,
            sparse_embedding=sparse_embeddings,
            retrieval_mode=RetrievalMode.HYBRID,
            vector_name=DENSE_VECTOR_NAME,
            sparse_vector_name=SPARSE_VECTOR_NAME,
        )

    return QdrantVectorStore(
        client=client,
        collection_name=DENSE_COLLECTION,
        embedding=embeddings,
    )


def ask_retriever(
    question: str,
    vector_store,
    reranker=None,
    k: int = FINAL_K,
    candidate_k: int = CANDIDATE_K,
    show_content: bool = False,
    document_ids=None,
) -> dict:
    """Return compact chunk references, optionally ordered by cross-encoder relevance.

    Hybrid mode combines dense and BM25 results with Qdrant's default RRF.
    Reranker scores are not calibrated probabilities. No arbitrary cutoff is used.
    """
    if k < 1 or candidate_k < 1:
        raise ValueError("k and candidate_k must be positive integers")
    if not question.strip():
        return {"chunks": []}

    fetch_k = max(k, candidate_k) if reranker is not None else k
    # Filter before hybrid search and reranking so unrelated PDFs cannot crowd out hits.
    filters = {}
    if document_ids is not None:
        filters["filter"] = Filter(must=[FieldCondition(
            key="metadata.document_id", match=MatchAny(any=list(document_ids))
        )])
    candidates = vector_store.similarity_search_with_score(question, k=fetch_k, **filters)
    if document_ids is not None:
        candidates = [(doc, score) for doc, score in candidates
                      if doc.metadata.get("document_id") in document_ids]

    print(f"\nQuestion: {question}")
    print(f"Mode: {'hybrid (dense + BM25 + RRF)' if USE_HYBRID else 'dense only'}")
    print(f"First-stage candidates retrieved: {len(candidates)}")

    if not candidates:
        print("No chunks found.")
        return {"chunks": []}

    # Keep the original retrieval position and score for diagnostics.
    if reranker is not None:
        pairs = [(question, doc.page_content) for doc, _ in candidates]
        rerank_scores = reranker.predict(pairs)
        ranked = [
            (doc, float(first_score), first_rank, float(rerank_score))
            for first_rank, ((doc, first_score), rerank_score) in enumerate(
                zip(candidates, rerank_scores), start=1
            )
        ]
        ranked.sort(key=lambda item: item[3], reverse=True)
    else:
        ranked = [
            (doc, float(first_score), first_rank, None)
            for first_rank, (doc, first_score) in enumerate(candidates, start=1)
        ]

    chunks = []
    for rank, (doc, first_score, first_rank, rerank_score) in enumerate(ranked[:k], start=1):
        metadata = doc.metadata
        final_score = rerank_score if rerank_score is not None else first_score
        chunk = {
            "chunk_id": metadata.get("chunk_id"),
            "source": metadata.get("source_filename"),
            "page": metadata.get("page_number"),
            "section": metadata.get("section_heading"),
            "relevance_score": round(final_score, 4),
            "first_stage_rank": first_rank,
            "first_stage_score": round(first_score, 4),
        }
        chunks.append(chunk)

        print(f"\n{'=' * 50}")
        print(f"Result {rank} (first-stage rank {first_rank})")
        print(f"First-stage {'RRF' if USE_HYBRID else 'dense'} score: {first_score:.4f}")
        if rerank_score is not None:
            print(f"Cross-Encoder score: {rerank_score:.4f}")
        print(f"Chunk ID: {chunk['chunk_id']}")
        print(f"Source: {chunk['source']}")
        print(f"Page: {chunk['page']}")
        print(f"Section: {chunk['section']}")
        if show_content:
            print(f"Content: {doc.page_content}")

    return {"chunks": chunks}


if __name__ == "__main__":
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    sparse_embeddings = FastEmbedSparse(model_name=SPARSE_MODEL) if USE_HYBRID else None
    reranker = CrossEncoder(RERANKER_MODEL) if USE_RERANKER else None

    print(f"\nMode: hybrid={USE_HYBRID}, reranker={USE_RERANKER}")
    collection_name = HYBRID_COLLECTION if USE_HYBRID else DENSE_COLLECTION
    client = QdrantClient(path=QDRANT_PATH)

    try:
        if not client.collection_exists(collection_name):
            raise RuntimeError(
                f"Collection '{collection_name}' not found. "
                "Run 'uv run python vector_store.py --rebuild' first."
            )

        vector_store = get_vector_store(client, embeddings, sparse_embeddings)

        while True:
            question = input("\nEnter your question (or 'exit' to quit): ").strip()
            if question.lower() in ("exit", "quit"):
                print("Exiting InsightForge retriever.")
                break
            if not question:
                continue

            result = ask_retriever(
                question,
                vector_store,
                reranker=reranker,
                k=FINAL_K,
                candidate_k=CANDIDATE_K,
                show_content=True,  # Terminal debugging only; not sent to Planner.
            )
            print(f"\nFinal chunks returned: {len(result['chunks'])}")
    finally:
        client.close()
