import math
import os
import random
import re
from web_tools import refetch_article
from source_policy import stored_only, require_source

import json
from source_resolver import read_source
from qdrant_client.models import (
    Filter,
    FieldCondition,
    MatchAny
)

from transformers import AutoTokenizer
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


from writer_schema import WriterReport
from fact_checker_schema import (
    ClaimVerification,
    VerificationSummary,
    FactCheckerResult
)

# FactChecker builds its own in-memory index. PDF collections stay on MiniLM.
EMBEDDING_MODEL = os.getenv("FACTCHECKER_EMBEDDING_MODEL") or "sentence-transformers/all-MiniLM-L6-v2"
SIMILARITY_THRESHOLD = 0.85
PASSAGE_TOKEN_LIMIT = 200
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])|\n\s*\n")


def _matching_text(text):
    # Normalize formatting on both sides of the cosine check, never the saved evidence.
    text = " ".join(text.replace("‑", "-").replace("‐", "-").split())
    text = re.sub(r"(?<=\d) *(?:percent\b|per cent\b|%)", "%", text, flags=re.I)
    return re.sub(r"\bQ([1-4])\b", lambda m: ("first", "second", "third", "fourth")[int(m[1])-1]
                  + " quarter", text)


def extract_claims(report: WriterReport):
    claims = []
    counter = 1

    # Executive summary claims
    for claim in report.executive_summary:
        claims.append({
            "claim_id": f"FC{counter:03d}",
            "statement": claim.statement,
            "evidence_ids": claim.evidence_ids,
            "section": "Executive Summary"
        })

        counter += 1

    # Thematic section claims
    for section in report.sections:
        for claim in section.claims:
            claims.append({
                "claim_id": f"FC{counter:03d}",
                "statement": claim.statement,
                "evidence_ids": claim.evidence_ids,
                "section": section.heading
            })

            counter += 1

    return claims

def sample_claims(
    claims,
    sample_rate=0.20,
    min_claims=5,
    seed=None
):
    total_claims = len(claims)

    sample_size = min(
        total_claims,
        max(
            min_claims,
            math.ceil(total_claims * sample_rate)
        )
    )

    rng = random.Random(seed)

    return rng.sample(claims, sample_size)

def get_claim_source_ids(claim, evidence_lookup):

    source_ids = []

    for evidence_id in claim["evidence_ids"]:

        evidence = evidence_lookup.get(evidence_id)

        if evidence is None:
            continue  # verify_claim records the missing citation.

        source_ids.append(
            evidence["primary_source_id"]
        )

        source_ids.extend(
            evidence.get("supporting_source_ids", [])
        )

        source_ids.extend(
            evidence.get("conflicting_source_ids", [])
        )

    return list(dict.fromkeys(source_ids))

def retrieve_original_source(source_id):

    # Restrict offline verification to this run's saved evidence.
    if stored_only():
        require_source("stored_only", source_id)
    source = read_source(source_id)

    if source.get("status") != "success":
        raise ValueError(
            f"Unable to retrieve source: {source_id}"
        )

    source_type = source.get("source_type")
    metadata = source.get("metadata", {})
    content = source.get("content")

    # Fresh verification for web sources
    if source_type == "web" and not stored_only():

        url = metadata.get("url")

        if not url:
            raise ValueError(
                f"Missing URL for source: {source_id}"
            )

        content = refetch_article(url)
        verification_method = "fresh_web_retrieval"

    elif source_type in ("pdf_chunk", "database", "prior_report", "web"):

        verification_method = "saved_source_retrieval"

    else:
        raise ValueError(
            f"Unsupported source type: {source_type}"
        )

    if not content:
        raise ValueError(
            f"Empty source content: {source_id}"
        )

    if not isinstance(content, str):
        content = json.dumps(
            content,
            ensure_ascii=False,
            default=str
        )

    return {
        "source_id": source_id,
        "source_type": source_type,
        "metadata": metadata,
        "content": content,
        "verification_method": verification_method
    }

def retrieve_claim_sources(sampled_claims, evidence_lookup):

    source_cache = {}
    retrieval_errors = {}

    for claim in sampled_claims:

        source_ids = get_claim_source_ids(
            claim, evidence_lookup
        )

        for source_id in source_ids:

            if (
                source_id in source_cache
                or source_id in retrieval_errors
            ):
                continue

            try:
                source_cache[source_id] = (
                    retrieve_original_source(source_id)
                )

            except Exception as error:
                retrieval_errors[source_id] = str(error)

    return source_cache, retrieval_errors

def create_verification_store():

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"local_files_only": True} if stored_only() else {},
    )

    embedding_dim = len(
        embeddings.embed_query("dimension check")
    )

    client = QdrantClient(":memory:")

    collection_name = "fact_check_verification"

    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=embedding_dim,
            distance=Distance.COSINE
        )
    )

    vector_store = QdrantVectorStore(
        client=client,
        collection_name=collection_name,
        embedding=embeddings
    )

    return client, vector_store

def prepare_verification_documents(source_cache):
    if not source_cache:
        return []

    tokenizer = AutoTokenizer.from_pretrained(
        EMBEDDING_MODEL, local_files_only=stored_only()
    )

    splitter = RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        tokenizer=tokenizer,
        chunk_size=120,
        chunk_overlap=30
    )

    documents = []

    for source_id, source in source_cache.items():
        content = source["content"]
        boundaries = [0]
        boundaries.extend(match.end() for match in SENTENCE_BOUNDARY.finditer(content))
        boundaries.append(len(content))
        metadata = {
            "source_id": source_id,
            "source_type": source["source_type"],
            "verification_method": source["verification_method"]
        }
        passages = []

        # Index single sentences and adjacent pairs so matches can use nearby context.
        for start in range(len(boundaries) - 1):
            for end in range(start + 1, min(start + 3, len(boundaries))):
                passage = content[boundaries[start]:boundaries[end]].strip()
                if not passage:
                    continue
                # Keep the full sentence and also index substantial semicolon-separated clauses.
                if end == start + 1 and ";" in passage:
                    for clause in re.split(r";\s+", passage):
                        if len(clause.split()) >= 10 and len(tokenizer.encode(clause)) <= PASSAGE_TOKEN_LIMIT:
                            passages.append(clause)
                if len(tokenizer.encode(passage)) <= PASSAGE_TOKEN_LIMIT:
                    passages.append(passage)
                elif end == start + 1:
                    passages.extend(splitter.split_text(passage))

        documents.extend(
            Document(page_content=_matching_text(passage), metadata={**metadata, "original": passage})
            for passage in dict.fromkeys(passages)
        )

    return documents

def index_verification_sources(vector_store, source_cache):

    documents = prepare_verification_documents(
        source_cache
    )

    if documents:
        vector_store.add_documents(documents)

    return len(documents)

def calculate_similarity(
    statement,
    source_ids,
    vector_store
):

    if not source_ids:
        return None

    source_filter = Filter(
        must=[
            FieldCondition(
                key="metadata.source_id",
                match=MatchAny(any=source_ids)
            )
        ]
    )

    results = vector_store.similarity_search_with_score(
        query=_matching_text(statement),
        k=5,
        filter=source_filter
    )

    if not results:
        return None

    best_document, best_score = max(
        results,
        key=lambda result: result[1]
    )

    return {
        "similarity_score": float(best_score),
        "matched_content": best_document.metadata.get("original", best_document.page_content),
        "matched_source_id": best_document.metadata["source_id"]
    }

def verify_claim(
    claim,
    evidence_lookup,
    vector_store,
    threshold=SIMILARITY_THRESHOLD
):

    source_ids = []
    scores = []
    reasons = []

    for evidence_id in claim["evidence_ids"]:

        evidence = evidence_lookup.get(evidence_id)

        if evidence is None:
            reasons.append(
                f"Unknown evidence: {evidence_id}"
            )
            continue

        supporting_ids = [
            evidence["primary_source_id"],
            *evidence.get("supporting_source_ids", [])
        ]

        source_ids.extend(supporting_ids)

        result = calculate_similarity(
            evidence["claim"],
            supporting_ids,
            vector_store
        )

        if result is None:
            reasons.append(
                f"No matching content for {evidence_id}"
            )
            continue

        score = result["similarity_score"]
        scores.append(score)

        if score < threshold:
            reasons.append(
                f"{evidence_id}: similarity "
                f"{score:.3f} below {threshold}"
            )
    # Score the Writer statement once against all cited supporting sources.
    source_ids = list(dict.fromkeys(source_ids))
    writer_result = calculate_similarity(
        claim["statement"],
        source_ids,
        vector_store
    )

    if writer_result is None:
        reasons.append(
            "No matching content for Writer statement"
        )

    else:
        writer_score = writer_result["similarity_score"]
        scores.append(writer_score)

        if writer_score < threshold:
            reasons.append(
                f"Writer statement similarity "
                f"{writer_score:.3f} below {threshold}"
            )

    similarity_score = min(scores) if scores else None

    if not claim["evidence_ids"]:
        reasons.append("No cited evidence")

    if not reasons and scores:
        status = "VERIFIED"
    else:
        status = "UNVERIFIED"

    return ClaimVerification(
        claim_id=claim["claim_id"],
        statement=claim["statement"],
        evidence_ids=claim["evidence_ids"],
        source_ids=source_ids,
        similarity_score=similarity_score,
        status=status,
        reason="; ".join(reasons) if reasons else None
    )

def generate_verification_summary(results):

    total_checked = len(results)

    unverified_claims = [
        result
        for result in results
        if result.status == "UNVERIFIED"
    ]

    failed = len(unverified_claims)

    passed = total_checked - failed

    pass_rate = (
        round(passed / total_checked * 100, 2)
        if total_checked > 0
        else 0.0
    )

    return VerificationSummary(
        total_checked=total_checked,
        passed=passed,
        failed=failed,
        pass_rate=pass_rate,
        unverified_claims=unverified_claims
    )
def mark_unverified_claims(markdown_report, claims, results):

    unverified_ids = {
        result.claim_id
        for result in results
        if result.status == "UNVERIFIED"
    }

    if not unverified_ids:
        return markdown_report

    lines = markdown_report.splitlines(keepends=True)
    cursor = 0

    for claim in claims:

        statement = claim["statement"]

        for index in range(cursor, len(lines)):

            line = lines[index].rstrip("\r\n")
            if line == statement or line.startswith(statement + " "):

                if claim["claim_id"] in unverified_ids:

                    lines[index] = (
                        statement
                        + " [UNVERIFIED]"
                        + lines[index][len(statement):]
                    )

                cursor = index + 1
                break

        else:
            raise ValueError(
                f"Cannot locate claim: {claim['claim_id']}"
            )

    return "".join(lines)

def fact_check_report(
    writer_output,
    sample_rate=0.20,
    min_claims=5,
    seed=None
):

    # Step 1: Load Writer output
    report = WriterReport.model_validate(
        writer_output["structured_report"]
    )

    evidence_lookup = writer_output["evidence_lookup"]

    # Step 2: Extract claims
    claims = extract_claims(report)

    # Step 3: Sample claims
    sampled_claims = sample_claims(
        claims,
        sample_rate=sample_rate,
        min_claims=min_claims,
        seed=seed
    )

    # Step 4: Retrieve original sources
    source_cache, retrieval_errors = (
        retrieve_claim_sources(
            sampled_claims,
            evidence_lookup
        )
    )

    if retrieval_errors:
        print("Source retrieval errors:", retrieval_errors)

    # Step 5: Create temporary Qdrant collection
    client, vector_store = create_verification_store()

    try:

        # Step 6: Index original source content
        index_verification_sources(
            vector_store,
            source_cache
        )

        # Step 7: Verify sampled claims
        results = [
            verify_claim(
                claim,
                evidence_lookup,
                vector_store
            )
            for claim in sampled_claims
        ]

        # Step 8: Generate summary
        summary = generate_verification_summary(results)

        # Step 9: Annotate Markdown
        markdown_report = mark_unverified_claims(
            writer_output["markdown_report"],
            claims,
            results
        )

        # Step 10: Return structured output
        return FactCheckerResult(
            verification_results=results,
            verification_summary=summary,
            markdown_report=markdown_report
        )

    finally:
        client.close()
