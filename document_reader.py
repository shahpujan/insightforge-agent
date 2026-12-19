
from pathlib import Path
from typing import Any
import re

from docling.document_converter import DocumentConverter
from docling.chunking import HybridChunker

from hashlib import sha256
from langchain_core.documents import Document

# pdf_path = Path("data/fictional_university_ai_strategy_2026.pdf")

# converter = DocumentConverter()
# result = converter.convert(str(pdf_path))
# document = result.document

#print("Document type:", type(document))
#print("Number of tables:", len(document.tables))


def normalise_label(label: Any) -> str:
    return str(getattr(label, "value", label)).lower()


def document_context(document: Any, file_path: Path) -> str:
    """Use a short title/byline prefix, stopping before numbered sections.

    The generated PDFs put the institution and its acronym in this header.
    Do not infer an institution from arbitrary mentions in the document body.
    """
    header = []
    for item in getattr(document, "texts", []):
        label = normalise_label(getattr(item, "label", None))
        if label in {"page_header", "page_footer"}:
            continue
        text = getattr(item, "text", "").strip()
        if re.match(r"^\d+[.)]\s", text):
            break
        if text:
            header.append(text)
        if len(header) == 2:
            break
    # Bound added context; never attach an entire first section to every chunk.
    title = " | ".join(header)[:300]
    return f"Source: {file_path.name}\nDocument: {title or file_path.stem}"

def table_to_layout_aware_text(
    doc_chunk: Any,
    document: Any,
    fallback_text: str,
) -> str:
    """
    Prefer a structured table export when Docling exposes one.
    Markdown keeps rows/columns explicit and reduces broken relationships.

    This function uses safe fallbacks because Docling's table-item API can vary
    slightly across versions.
    """
    doc_items = getattr(doc_chunk.meta, "doc_items", None) or []
    content_parts: list[str] = []
    has_table = False

    for item in doc_items:
        label = normalise_label(getattr(item, "label", None))

        if "table" not in label:
            # Resolve the original item so prose in mixed chunks is preserved.
            original = next(
                (text for text in getattr(document, "texts", [])
                 if getattr(text, "self_ref", None) == getattr(item, "self_ref", None)),
                item,
            )
            text = getattr(original, "text", "").strip()
            if text:
                content_parts.append(text)
            else:
                # Unknown non-table content: retain the original representation
                # rather than silently losing information during reconstruction.
                return fallback_text
            continue

        # Resolve the table reference against the original document.
        table_ref = getattr(item, "self_ref", None)

        matching_table = next(
            (
                table
                for table in document.tables
                if getattr(table, "self_ref", None) == table_ref
            ),
            None,
        )

        if matching_table is None:
            raise ValueError(
                f"Could not resolve table reference: {table_ref}"
            )

        # Export the original structured table.
        df = matching_table.export_to_dataframe(doc=document)

        if df is None or df.empty:
            raise ValueError(
                f"Structured table export returned no data: {table_ref}"
            )

        content_parts.append(df.to_markdown(index=False))
        has_table = True

    if not has_table:
        return fallback_text

    headings = getattr(doc_chunk.meta, "headings", None) or []
    breadcrumb = " > ".join(headings)
    table_text = "\n\n".join(content_parts)

    if breadcrumb:
        return f"{breadcrumb}\n\n{table_text}".strip()

    return table_text.strip()


def make_document(
    doc_chunk: Any,
    document: Any,
    chunker: HybridChunker,
    file_path: Path,
    index: int,
    context: str = "",
) -> Document:
    """
    Convert a layout-aware Docling chunk into a LangChain Document.

    Preserve the existing chunk content and add source metadata
    for retrieval, filtering and citations.
    """
    contextualized = chunker.contextualize(doc_chunk)

    # Reuse the working layout-aware table conversion.
    page_content = table_to_layout_aware_text(
        doc_chunk,
        document,
        contextualized,
    )
    if context:
        page_content = f"{context}\n\n{page_content}"

    headings = getattr(doc_chunk.meta, "headings", None) or []
    doc_items = getattr(doc_chunk.meta, "doc_items", None) or []

    pages = sorted({
        prov.page_no
        for item in doc_items
        for prov in (getattr(item, "prov", None) or [])
        if getattr(prov, "page_no", None) is not None
    })

    is_table = any(
        "table" in normalise_label(getattr(item, "label", None))
        for item in doc_items
    )

    chunk_id = sha256(
        f"{file_path.name}:{index}:{page_content}".encode("utf-8")
    ).hexdigest()[:16]

    metadata = {
        "chunk_id": chunk_id,
        "source_filename": file_path.name,
        "page_number": pages[0] if pages else None,
        "page_numbers": pages,
        "section_heading": " > ".join(headings),
        "chunk_type": "table" if is_table else "text",
    }

    return Document(
        page_content=page_content.strip(),
        metadata=metadata,
    )


# def load_documents(pdf_path: Path) -> list[Document]:
#     """
#     Read a PDF and return layout-aware LangChain Documents
#     with source metadata.
#     """
#     converter = DocumentConverter()
#     result = converter.convert(str(pdf_path))
#     document = result.document

#     chunker = HybridChunker()
#     chunks = list(chunker.chunk(document))
#     context = document_context(document, pdf_path)

#     documents = []

#     for i, chunk in enumerate(chunks, start=1):
#         langchain_doc = make_document(
#             doc_chunk=chunk,
#             document=document,
#             chunker=chunker,
#             file_path=pdf_path,
#             index=i,
#             context=context,
#         )

#         documents.append(langchain_doc)

#     return documents

def load_documents(
    pdf_path: Path,
    converter: DocumentConverter | None = None,
    chunker: HybridChunker | None = None,
) -> list[Document]:
    """
    Read a PDF and return layout-aware LangChain Documents.
    Reuse the converter and chunker when processing multiple PDFs.
    """

    # Reuse existing instances, or create them when not provided
    if converter is None:
        converter = DocumentConverter()

    if chunker is None:
        chunker = HybridChunker()

    # Step 1: Convert PDF using Docling
    result = converter.convert(str(pdf_path))
    document = result.document

    # Step 2: Chunk the document
    chunks = list(chunker.chunk(document))

    # Step 3: Extract document-level context
    context = document_context(document, pdf_path)

    # Step 4: Convert chunks to LangChain Documents
    documents = []

    for i, chunk in enumerate(chunks, start=1):
        langchain_doc = make_document(
            doc_chunk=chunk,
            document=document,
            chunker=chunker,
            file_path=pdf_path,
            index=i,
            context=context,
        )

        documents.append(langchain_doc)

    return documents


if __name__ == "__main__":
    pdf_path = Path(
        "data/fictional_university_ai_strategy_2026.pdf"
    )

    documents = load_documents(pdf_path)

    print(f"\nTotal LangChain documents: {len(documents)}")

    for i, doc in enumerate(documents, start=1):
        print(f"\n{'=' * 60}")
        print(f"Chunk {i}")
        print("Metadata:", doc.metadata)
        print("Content:")
        print(doc.page_content)
