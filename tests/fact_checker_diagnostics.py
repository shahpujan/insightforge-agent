"""Compare source passages on the saved fixed sample; never runs upstream agents.

Run from the project root: python tests/fact_checker_diagnostics.py
First invocation fetches fresh sources; subsequent invocations reuse that exact
snapshot for controlled chunking comparisons.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import fact_checker_agent as fc
from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore
from qdrant_client.models import Distance, VectorParams
from writer_schema import WriterReport


def sentence_documents(cache, tokenizer):
    fallback = fc.RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        tokenizer, chunk_size=120, chunk_overlap=30)
    documents = []
    for sid, source in cache.items():
        content = source["content"]
        boundaries = [0, *[m.end() for m in re.finditer(
            r"(?<=[.!?])\s+(?=[A-Z])|\n\s*\n", content)], len(content)]
        seen = set()
        for start in range(len(boundaries) - 1):
            for width in (1, 2):
                end = min(start + width, len(boundaries) - 1)
                passage = content[boundaries[start]:boundaries[end]].strip()
                if not passage or passage in seen:
                    continue
                seen.add(passage)
                parts = [passage] if len(tokenizer.encode(passage)) <= 200 else (
                    fallback.split_text(passage) if width == 1 else [])
                for part in parts:
                    documents.append(Document(page_content=part, metadata={
                        "source_id": sid, "source_type": source["source_type"],
                        "verification_method": source["verification_method"],
                        "start_index": content.find(part, boundaries[start]),
                    }))
    return documents


def main():
    path = ROOT / "data/fact_checker_diagnostics.json"
    writer = json.loads((ROOT / "writer_output.json").read_text())
    saved = json.loads((ROOT / "fact_checker_output.json").read_text())
    claims = fc.sample_claims(fc.extract_claims(WriterReport.model_validate(writer["structured_report"])), seed=42)
    assert [c["claim_id"] for c in claims] == [c["claim_id"] for c in saved["verification_results"]]
    if path.exists():
        audit = json.loads(path.read_text())
        assert audit["sample"] == claims, "Saved Writer/sample changed"
        cache = audit["fresh_sources"]
    else:
        cache, errors = fc.retrieve_claim_sources(claims, writer["evidence_lookup"])
        if errors:
            raise ValueError(errors)
        audit = {"sample": claims, "original_results": saved["verification_results"],
                 "fresh_sources": cache, "modes": {}}
        path.write_text(json.dumps(audit, ensure_ascii=False, indent=2))
    client, initial = fc.create_verification_store()
    embeddings = initial.embeddings
    tokenizer = fc.AutoTokenizer.from_pretrained(fc.EMBEDDING_MODEL)
    model = getattr(embeddings, "_client", None) or getattr(embeddings, "client", None)
    audit["model_max_seq_length"] = model.max_seq_length
    audit["query_tokens"] = {c["claim_id"]: len(tokenizer.encode(c["statement"])) for c in claims}
    try:
        for mode in ("baseline200", "small80", "sentence_windows"):
            if mode in audit["modes"]:
                continue
            if mode == "sentence_windows":
                docs = sentence_documents(cache, tokenizer)
            else:
                splitter = fc.RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
                    tokenizer, chunk_size=200 if mode == "baseline200" else 80,
                    chunk_overlap=40 if mode == "baseline200" else 20)
                docs = splitter.split_documents([Document(page_content=s["content"], metadata={
                    "source_id": sid, "source_type": s["source_type"],
                    "verification_method": s["verification_method"]}) for sid, s in cache.items()])
            client.create_collection(mode, vectors_config=VectorParams(
                size=model.get_sentence_embedding_dimension(), distance=Distance.COSINE))
            store = QdrantVectorStore(client=client, collection_name=mode, embedding=embeddings)
            store.add_documents(docs)
            details = []
            for claim in claims:
                evidence_results = {}
                ids = []
                for eid in claim["evidence_ids"]:
                    e = writer["evidence_lookup"][eid]
                    allowed = [e["primary_source_id"], *e.get("supporting_source_ids", [])]
                    ids.extend(allowed)
                    evidence_results[eid] = {"claim": e["claim"], "original_excerpt": e["evidence_excerpt"],
                        **(fc.calculate_similarity(e["claim"], allowed, store) or {})}
                match = fc.calculate_similarity(claim["statement"], list(dict.fromkeys(ids)), store)
                scores = [r["similarity_score"] for r in evidence_results.values()] + [match["similarity_score"]]
                details.append({"claim_id": claim["claim_id"], "statement": claim["statement"],
                    "evidence_matches": evidence_results, "writer_match": match,
                    "minimum_score": min(scores), "verified_original_rule": min(scores) >= .85})
            audit["modes"][mode] = {"chunk_count": len(docs),
                "max_chunk_tokens": max(len(tokenizer.encode(d.page_content)) for d in docs), "claims": details}
            path.write_text(json.dumps(audit, ensure_ascii=False, indent=2))
            print(mode, [(d["claim_id"], round(d["minimum_score"], 4),
                          round(d["writer_match"]["similarity_score"], 4)) for d in details], flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    main()
