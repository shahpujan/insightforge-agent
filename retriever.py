
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

QDRANT_PATH = "data/qdrant_storage"
COLLECTION_NAME = "insightforge_documents"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def get_retriever(client, embeddings, k=8):

    vector_store = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embeddings,
    )

    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": k},
    )

def ask_retriever(question: str, retriever):

    results = retriever.invoke(question)

    print(f"\nQuestion: {question}")
    print(f"\nRetrieved {len(results)} chunks")
    print("\nSources retrieved:")

    for i, doc in enumerate(results, start=1):
        print(f"\n{'=' * 50}")
        print(f"Result {i}")
        print("Chunk ID:", doc.metadata.get("chunk_id"))
        print("Source:", doc.metadata.get("source_filename"))
        print("Page:", doc.metadata.get("page_number"))
        print("Section:", doc.metadata.get("section_heading"))
        print("Content:", doc.page_content)


if __name__ == "__main__":

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )

    client = QdrantClient(path=QDRANT_PATH)

    try:
        retriever = get_retriever(
            client=client,
            embeddings=embeddings,
            k=8,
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

            ask_retriever(question, retriever)

    finally:
        client.close()