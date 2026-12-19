from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

QDRANT_PATH = "data/qdrant_storage"
#COLLECTION_NAME = "insightforge_documents"
COLLECTION_NAME = "insightforge_research_10pdf"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# CHANGE 3: chunks scoring below this are treated as "not relevant" and dropped.
# 0.25 is a STARTING value based on your first experiments
# (off-topic top score was ~0.09, on-topic matches were ~0.35-0.57).
# Tune it later using borderline questions.
SCORE_THRESHOLD = 0.25


# CHANGE 1a: this used to build a retriever with as_retriever(...).
# as_retriever throws scores away, so we now return the vector store itself.
def get_vector_store(client, embeddings):

    return QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embeddings,
    )


def ask_retriever(question: str, vector_store, k=8, score_threshold=SCORE_THRESHOLD):

    # CHANGE 1b: similarity_search_with_score returns (chunk, score) pairs
    all_results = vector_store.similarity_search_with_score(question, k=k)

    # CHANGE 3 (continued): keep only chunks that score at or above the threshold
    results = [
        (doc, score) for doc, score in all_results if score >= score_threshold
    ]

    print(f"\nQuestion: {question}")
    print(
        f"\nRetrieved {len(all_results)} chunks, "
        f"kept {len(results)} at or above score {score_threshold}"
    )

    # If nothing passed the threshold, say so clearly and return an empty list
    if not results:
        print("\nNo relevant chunks found for this question.")
        return []

    print("\nSources retrieved:")

    # CHANGE 2: collect each result in a dictionary and return it,
    # so other code (later, your agents) can use the data, not just see it printed.
    cleaned = []

    for i, (doc, score) in enumerate(results, start=1):
        print(f"\n{'=' * 50}")
        print(f"Result {i}")
        print("Score:", round(float(score), 4))  # NEW: the relevance score
        print("Chunk ID:", doc.metadata.get("chunk_id"))
        print("Source:", doc.metadata.get("source_filename"))
        print("Page:", doc.metadata.get("page_number"))
        print("Section:", doc.metadata.get("section_heading"))
        print("Content:", doc.page_content)

        cleaned.append(
            {
                "chunk_id": doc.metadata.get("chunk_id"),
                "source": doc.metadata.get("source_filename"),
                "page": doc.metadata.get("page_number"),
                "section": doc.metadata.get("section_heading"),
                "score": round(float(score), 4),
                "text": doc.page_content,
            }
        )

    return cleaned


if __name__ == "__main__":

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )

    client = QdrantClient(path=QDRANT_PATH)

    try:
        vector_store = get_vector_store(
            client=client,
            embeddings=embeddings,
        )

        while True:
            question = input(
                "\nEnter your question (or 'exit' to quit): "
            ).strip()

            if question.lower() in ("exit", "quit"):
                print("Exiting InsightForge retriever.")
                break

            if not question:
                continue

            ask_retriever(question, vector_store, k=8)

    finally:
        client.close()
