from pathlib import Path
import argparse
import logging
from uuid import uuid5, NAMESPACE_URL

from docling.document_converter import DocumentConverter
from docling.chunking import HybridChunker

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore, RetrievalMode, FastEmbedSparse
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    Modifier,
    SparseVectorParams,
    VectorParams,
)

from document_reader import load_documents


# Configuration
PDF_DIR = Path("data/research_pdfs")
QDRANT_PATH = "data/qdrant_storage"

# Two collections built from the same chunks, so you can compare them:
#   DENSE_COLLECTION  = dense (meaning) search only
#   HYBRID_COLLECTION = dense + BM25 (keyword) search
DENSE_COLLECTION = "insightforge_research_10pdf"
HYBRID_COLLECTION = "insightforge_research_hybrid"

# Vector names inside the hybrid collection. The retriever must use the SAME names.
DENSE_VECTOR_NAME = "langchain-dense"
SPARSE_VECTOR_NAME = "langchain-sparse"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SPARSE_MODEL = "Qdrant/bm25"

MAX_PDFS = 10
MAX_PDF_MB = 20


def find_pdfs(pdf_dir: Path) -> list[Path]:
    """
    Find PDF files and validate assignment limits.
    Maximum 10 PDFs, maximum 20 MB each.
    """

    if not pdf_dir.is_dir():
        raise ValueError(f"PDF directory does not exist: {pdf_dir}")

    pdf_paths = sorted(
        path
        for path in pdf_dir.iterdir()
        if path.is_file() and path.suffix.lower() == ".pdf"
    )

    if not pdf_paths:
        raise ValueError(f"No PDFs found in {pdf_dir}")

    if len(pdf_paths) > MAX_PDFS:
        raise ValueError(
            f"Found {len(pdf_paths)} PDFs. Maximum allowed is {MAX_PDFS}."
        )

    max_bytes = MAX_PDF_MB * 1024 * 1024

    for pdf_path in pdf_paths:
        if pdf_path.stat().st_size > max_bytes:
            raise ValueError(f"{pdf_path.name} exceeds {MAX_PDF_MB} MB")

    return pdf_paths


def ensure_dense_collection(client: QdrantClient, embedding_dim: int):
    """Create the dense-only collection if it does not exist."""
    if not client.collection_exists(DENSE_COLLECTION):
        client.create_collection(
            collection_name=DENSE_COLLECTION,
            vectors_config=VectorParams(
                size=embedding_dim,
                distance=Distance.COSINE,
            ),
        )


def ensure_hybrid_collection(client: QdrantClient, embedding_dim: int):
    """
    Create the hybrid collection if it does not exist.

    A hybrid collection needs NAMED vectors:
      - one dense vector (meaning)
      - one sparse vector (BM25 keywords)
    The Modifier.IDF setting tells Qdrant to apply BM25's
    "rare words matter more" weighting when searching.
    """
    if not client.collection_exists(HYBRID_COLLECTION):
        client.create_collection(
            collection_name=HYBRID_COLLECTION,
            vectors_config={
                DENSE_VECTOR_NAME: VectorParams(
                    size=embedding_dim,
                    distance=Distance.COSINE,
                ),
            },
            sparse_vectors_config={
                SPARSE_VECTOR_NAME: SparseVectorParams(
                    modifier=Modifier.IDF,
                ),
            },
        )


def create_document_stores(client):
    # Initialise the dense and sparse models once
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    sparse_embeddings = FastEmbedSparse(model_name=SPARSE_MODEL)

    # Read the vector size from the model instead of hardcoding 384
    embedding_dim = len(embeddings.embed_query("dimension check"))

    # Create collections if they do not exist
    ensure_dense_collection(client, embedding_dim)
    ensure_hybrid_collection(client, embedding_dim)

    # Two separate vector store objects, one per collection
    dense_store = QdrantVectorStore(
        client=client,
        collection_name=DENSE_COLLECTION,
        embedding=embeddings,
    )

    hybrid_store = QdrantVectorStore(
        client=client,
        collection_name=HYBRID_COLLECTION,
        embedding=embeddings,
        sparse_embedding=sparse_embeddings,
        retrieval_mode=RetrievalMode.HYBRID,
        vector_name=DENSE_VECTOR_NAME,
        sparse_vector_name=SPARSE_VECTOR_NAME,
    )

    return dense_store, hybrid_store


def index_documents(stores, documents, *, rollback_client=None):
    """Use the same point IDs as the evidence resolver in both collections."""
    ids = [str(uuid5(NAMESPACE_URL, doc.metadata["chunk_id"])) for doc in documents]
    try:
        for store in stores:
            store.add_documents(documents=documents, ids=ids)
    except Exception:
        # Only uploads have fresh IDs that are safe to remove on partial writes.
        if rollback_client is not None:
            for name in (DENSE_COLLECTION, HYBRID_COLLECTION):
                try:
                    rollback_client.delete(collection_name=name, points_selector=ids)
                except Exception:
                    logging.exception("Could not roll back PDF points in %s", name)
        raise


def store_documents(rebuild: bool = False):

    # Find all PDFs
    pdf_paths = find_pdfs(PDF_DIR)
    print(f"\nPDFs found: {len(pdf_paths)}")

    # Initialise Docling components once
    converter = DocumentConverter()
    chunker = HybridChunker()

    documents = []
    failed_files = []

    # Process all PDFs using the shared Docling instances
    # (document_reader.load_documents must accept converter= and chunker=)
    for pdf_path in pdf_paths:
        try:
            pdf_documents = load_documents(
                pdf_path,
                converter=converter,
                chunker=chunker,
            )
            documents.extend(pdf_documents)
            print(f"{pdf_path.name}: {len(pdf_documents)} chunks")

        except Exception as error:
            failed_files.append(pdf_path.name)
            print(f"FAILED {pdf_path.name}: {error}")

    if failed_files:
        raise RuntimeError(
            f"Ingestion stopped because these PDFs failed: {failed_files}"
        )

    if not documents:
        raise ValueError("No documents generated.")

    print(f"\nTotal chunks generated: {len(documents)}")

    # Connect to local Qdrant
    client = QdrantClient(path=QDRANT_PATH)

    try:
        # Delete BOTH collections only when --rebuild is supplied
        if rebuild:
            for name in (DENSE_COLLECTION, HYBRID_COLLECTION):
                if client.collection_exists(name):
                    client.delete_collection(collection_name=name)
                    print(f"Cleared collection: {name}")

        index_documents(create_document_stores(client), documents)

        # Verify BOTH counts match the number of chunks generated
        for name in (DENSE_COLLECTION, HYBRID_COLLECTION):
            count = client.count(collection_name=name, exact=True).count
            status = "OK" if count == len(documents) else "MISMATCH"
            print(f"{name}: {count} stored ({status})")

    finally:
        client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Ingest research PDFs into dense and hybrid Qdrant collections."
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Delete and recreate both collections before storing new chunks.",
    )
    args = parser.parse_args()
    store_documents(rebuild=args.rebuild)
