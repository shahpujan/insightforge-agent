
from pathlib import Path
from uuid import uuid5, NAMESPACE_URL

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models

from vector_store import QDRANT_PATH, EMBEDDING_MODEL

COLLECTION_NAME = "insightforge_sql_knowledge"
FILE_PATH = Path(__file__).parent / "sql_knowledge.md"


def load_sections():
    content = FILE_PATH.read_text(encoding="utf-8")
    sections = []
    current = []

    # Split on level-2 and level-3 headings
    for line in content.splitlines():
        if line.startswith(("## ", "### ")) and current:
            sections.append("\n".join(current).strip())
            current = []
        current.append(line)

    if current:
        sections.append("\n".join(current).strip())

    return [
        Document(
            page_content=section,
            metadata={
                "source": FILE_PATH.name,
                "domain": "student_analytics",
                "section_index": i,
            },
        )
        for i, section in enumerate(sections)
        if section.strip()
    ]


def index_sql_knowledge():
    documents = load_sections()
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )

    # Reuse existing local Qdrant storage
    client = QdrantClient(path=QDRANT_PATH)

    try:
        if not client.collection_exists(COLLECTION_NAME):
            client.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=models.VectorParams(
                    size=len(embeddings.embed_query("test")),
                    distance=models.Distance.COSINE,
                ),
            )

        vector_store = QdrantVectorStore(
            client=client,
            collection_name=COLLECTION_NAME,
            embedding=embeddings,
        )

        ids = [
            str(uuid5(
                NAMESPACE_URL,
                f"sql_knowledge:{i}"
            ))
            for i in range(len(documents))
        ]

        vector_store.add_documents(
            documents=documents,
            ids=ids,
        )

        print(
            f"Indexed {len(documents)} SQL knowledge "
            f"sections into {COLLECTION_NAME}"
        )

    finally:
        client.close()


if __name__ == "__main__":
    index_sql_knowledge()
