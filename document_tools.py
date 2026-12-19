from functools import lru_cache
from threading import RLock

from langchain_core.tools import tool
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import FastEmbedSparse
from entity_store import get_qdrant_client
from source_policy import require_source
from sentence_transformers import CrossEncoder

from retriever_reranker_rrf import (
    ask_retriever,
    get_vector_store,
    USE_HYBRID,
    USE_RERANKER,
    RERANKER_MODEL,
    FINAL_K,
    CANDIDATE_K,
)

from vector_store import (
    DENSE_COLLECTION,
    HYBRID_COLLECTION,
    EMBEDDING_MODEL,
    SPARSE_MODEL,
)


_retrieval_lock = RLock()


# Previously the entire function was cached without a client key. After owner
# shutdown it could return a vector store bound to the old, closed client.
def get_retrieval_components():
    """Initialise retrieval dependencies once per process."""
    with _retrieval_lock:
        return _load_retrieval_components(get_qdrant_client())


@lru_cache(maxsize=1)
def _load_retrieval_components(client):
    """Cache against client identity, including after close/reopen."""

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )

    sparse_embeddings = (
        FastEmbedSparse(model_name=SPARSE_MODEL)
        if USE_HYBRID
        else None
    )

    reranker = (
        CrossEncoder(RERANKER_MODEL)
        if USE_RERANKER
        else None
    )

    # Reuse the shared Qdrant client
    # client = QdrantClient(path=QDRANT_PATH)  # Old second owner caused locks.
    # Borrow the client supplied by get_retrieval_components; never close here.

    collection_name = (
        HYBRID_COLLECTION if USE_HYBRID else DENSE_COLLECTION
    )

    if not client.collection_exists(collection_name):
        raise RuntimeError(
            f"Collection '{collection_name}' not found. "
            "Run vector_store.py to populate the collection."
        )

    vector_store = get_vector_store(
        client,
        embeddings,
        sparse_embeddings,
    )

    return client, vector_store, reranker


@tool
def search_documents(query: str) -> dict:
    """
    Search indexed research PDFs for relevant evidence.

    Use this tool when the research task requires information
    from uploaded PDF documents.

    Returns chunk IDs, source filenames, page numbers,
    section headings and relevance scores.
    Does not return full document text.
    """

    # Document IDs are supplied by the run, never by the agent's query.
    document_ids = require_source("uploaded_pdf")
    if document_ids == ():
        raise PermissionError("No documents selected")
    _, vector_store, reranker = get_retrieval_components()

    result = ask_retriever(
        question=query,
        vector_store=vector_store,
        reranker=reranker,
        k=FINAL_K,
        candidate_k=CANDIDATE_K,
        show_content=False,
        document_ids=document_ids,
    )

    return result
