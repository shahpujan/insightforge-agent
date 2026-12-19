
from langchain_core.tools import tool
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from entity_store import get_qdrant_client, close_qdrant_client

from vector_store import EMBEDDING_MODEL
from source_policy import require_source

COLLECTION_NAME = "insightforge_sql_knowledge"


@tool
def retrieve_sql_context(question: str) -> str:
    """Retrieve relevant SQL business rules, joins and examples
    from the InsightForge SQL knowledge base.
    """
    require_source("database")
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )

    # Previous: client = QdrantClient(path=QDRANT_PATH) opened a second owner.
    client = get_qdrant_client()

    # Previous finally: client.close() -- tools must not close the shared client.
    vector_store = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embeddings,
    )

    results = vector_store.similarity_search(
        query=question,
        k=3
    )

    if not results:
        return "No relevant SQL knowledge found."

    context = []

    for i, doc in enumerate(results, start=1):
        context.append(
            f"Result {i}\n"
            f"Source: {doc.metadata.get('source')}\n"
            f"Content:\n{doc.page_content}"
        )

    return "\n\n---\n\n".join(context)


if __name__ == "__main__":
    question = "How do I calculate withdrawal rates by course?"

    try:
        result = retrieve_sql_context.invoke({
            "question": question
        })
    
        print(result)
    finally:
        close_qdrant_client()
