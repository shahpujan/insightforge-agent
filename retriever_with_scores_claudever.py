"""
Step 2: Retriever that returns RELEVANCE SCORES.

What changed from your old version?
- Old: vector_store.as_retriever(...)  -> returns chunks only, scores are thrown away
- New: vector_store.similarity_search_with_score(...) -> returns (chunk, score) pairs

We also return each result in a small, fixed shape (a dictionary with chunk_id,
source, page, section, score, text). Later agents will rely on this shape, so
keeping it consistent now saves you rework.
"""

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

QDRANT_PATH = "data/qdrant_storage"
COLLECTION_NAME = "insightforge_documents"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def get_vector_store(client, embeddings):
    """Connect to the existing Qdrant collection."""
    return QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embeddings,
    )


def retrieve(question: str, vector_store, k: int = 8) -> list[dict]:
    """
    Find the k chunks most similar to the question.

    Returns a list of dictionaries, best match first:
    {chunk_id, source, page, section, score, text}

    Score = cosine similarity. Higher means more similar.
    (1.0 = identical direction, near 0 = unrelated.)
    """
    # Returns a list of (Document, score) pairs
    results = vector_store.similarity_search_with_score(question, k=k)

    cleaned = []
    for doc, score in results:
        cleaned.append(
            {
                "chunk_id": doc.metadata.get("chunk_id"),
                "source": doc.metadata.get("source_filename"),
                "page": doc.metadata.get("page_number"),
                "section": doc.metadata.get("section_heading"),
                "score": round(float(score), 4),
                "text": doc.page_content,  # kept for debugging; later we'll stop returning this
            }
        )
    return cleaned


def print_results(question: str, results: list[dict], show_text: bool = True):
    """Pretty-print results so you can read them in the terminal."""
    print(f"\nQuestion: {question}")
    print(f"Retrieved {len(results)} chunks")

    for i, r in enumerate(results, start=1):
        print(f"\n{'=' * 50}")
        print(f"Result {i}   score: {r['score']}")
        print("Chunk ID:", r["chunk_id"])
        print("Source:  ", r["source"])
        print("Page:    ", r["page"])
        print("Section: ", r["section"])
        if show_text:
            print("Content: ", r["text"][:300], "...")  # first 300 characters only


def run_experiment(vector_store):
    """
    The learning experiment: compare scores for questions the PDF CAN answer
    versus questions it CANNOT.

    EDIT THESE LISTS with real questions about your PDF.
    """
    in_pdf_questions = [
        "What are teaching and learning funding milestones?",       # replace with your own
        "What are the success measures?",                # replace with your own
        "What is the delivery timeline?",                   # replace with your own
    ]
    off_topic_questions = [
        "What is the best pizza in Rome?",
        "How do I fix a flat bicycle tyre?",
        "Give me good movies names."
    ]

    print("\n" + "#" * 60)
    print("EXPERIMENT: top score vs 8th score")
    print("#" * 60)

    for label, questions in [
        ("IN PDF", in_pdf_questions),
        ("OFF TOPIC", off_topic_questions),
    ]:
        for q in questions:
            results = retrieve(q, vector_store, k=8)
            top = results[0]["score"] if results else None
            last = results[-1]["score"] if results else None
            print(f"[{label:9}] top={top}  8th={last}  | {q}")

    print("\nCopy these numbers into docs/learning_notes.md")


if __name__ == "__main__":
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    client = QdrantClient(path=QDRANT_PATH)

    try:
        store = get_vector_store(client, embeddings)

        mode = input("Type 'e' for the experiment, or press Enter to ask questions: ").strip().lower()

        if mode == "e":
            run_experiment(store)
        else:
            while True:
                question = input("\nEnter your question (or 'exit' to quit): ").strip()

                if question.lower() in ("exit", "quit"):
                    print("Exiting retriever.")
                    break
                if not question:
                    continue

                results = retrieve(question, store, k=8)
                print_results(question, results)
    finally:
        client.close()
