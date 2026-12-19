"""
Step 4: Cross-document retrieval test.

For each question in the answer key, we check:
- Which PDFs came back, and in what order?
- Did the EXPECTED PDF appear? At what rank? (rank 1 = best)
- How many chunks passed the score threshold?

Then we print a summary: hit@1, hit@3, hit@8.
"""

from langchain_huggingface import HuggingFaceEmbeddings
from qdrant_client import QdrantClient

from retriever_with_scores import (
    get_vector_store,
    SCORE_THRESHOLD,
    EMBEDDING_MODEL,
    QDRANT_PATH,
)

K = 8

BASELINE = "fictional_university_ai_strategy_2026.pdf"
PROGRESS = "03_scuf_ai_progress_report_2027.pdf"
SURVEY_SCUF_ANNUAL = "02_scuf_annual_report_2025.pdf"
NBU_STRATEGY = "06_northbridge_ai_strategy_2026_2029.pdf"
NBU_ANNUAL = "07_northbridge_annual_report_2025.pdf"
BIT_STRATEGY = "08_bayside_digital_transformation_strategy.pdf"
MARKET = "09_higher_education_ai_market_outlook_2026.pdf"
CLAIMS = "10_scuf_partnership_announcement_2027.pdf"

# The answer key: a question, plus which file(s) hold the answer.
# An empty "expected" list means "nothing relevant should be found".
# ADD YOUR OWN QUESTIONS HERE.
ANSWER_KEY = [
    {"question": "What is SCU-F's approved AI investment?",
     "expected": [BASELINE, PROGRESS]},
    {"question": "How many staff had been trained by September 2027?",
     "expected": [PROGRESS]},
    {"question": "What was the Compass correct-answer rate?",
     "expected": [PROGRESS]},
    {"question": "What is Northbridge University's AI investment and is it approved?",
     "expected": [NBU_STRATEGY]},
    {"question": "How much is Bayside Institute spending on AI experimentation?",
     "expected": [BIT_STRATEGY]},
    {"question": "Has SCU-F signed a contract with EduPilot Systems?",
     "expected": [BASELINE, CLAIMS]},
    {"question": "What was the student satisfaction score in 2025?",
     "expected": [SURVEY_SCUF_ANNUAL, NBU_ANNUAL]},
    {"question": "Why should AI investment figures not be compared directly?",
     "expected": [MARKET]},
    {"question": "best netflix movies",
     "expected": []},  # off-topic: expect nothing above the threshold
]


def short(name: str) -> str:
    """Shorten a filename so the table is readable."""
    return name[:28] if name else "?"


def run_test(vector_store):
    hit1 = hit3 = hit8 = 0
    in_pdf_total = 0
    offtopic_total = 0
    offtopic_ok = 0

    for item in ANSWER_KEY:
        question = item["question"]
        expected = item["expected"]

        results = vector_store.similarity_search_with_score(question, k=K)
        files = [doc.metadata.get("source_filename") for doc, _ in results]
        scores = [round(float(score), 3) for _, score in results]
        kept = sum(1 for s in scores if s >= SCORE_THRESHOLD)

        print(f"\nQ: {question}")

        if not expected:
            offtopic_total += 1
            passed = kept == 0
            offtopic_ok += passed
            print(f"   OFF-TOPIC: kept {kept} chunks -> {'PASS' if passed else 'FAIL'}")
            continue

        in_pdf_total += 1

        # Rank of the first result that comes from an expected file
        rank = next((i for i, f in enumerate(files, 1) if f in expected), None)

        if rank == 1:
            hit1 += 1
        if rank is not None and rank <= 3:
            hit3 += 1
        if rank is not None:
            hit8 += 1

        print(f"   Expected: {[short(e) for e in expected]}")
        print(f"   First expected file at rank: {rank}   |   chunks kept: {kept}")
        print("   Top 3:")
        for f, s in list(zip(files, scores))[:3]:
            marker = "  <-- expected" if f in expected else ""
            print(f"     {s:.3f}  {short(f)}{marker}")

    print("\n" + "=" * 60)
    print(f"SUMMARY ({in_pdf_total} in-PDF questions)")
    print(f"  hit@1: {hit1}/{in_pdf_total}   (expected file was result 1)")
    print(f"  hit@3: {hit3}/{in_pdf_total}   (expected file in top 3)")
    print(f"  hit@8: {hit8}/{in_pdf_total}   (expected file anywhere in top 8)")
    print(f"  off-topic correctly rejected: {offtopic_ok}/{offtopic_total}")
    print("\nCopy this into docs/learning_notes.md")


if __name__ == "__main__":
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    client = QdrantClient(path=QDRANT_PATH)

    try:
        store = get_vector_store(client, embeddings)
        run_test(store)
    finally:
        client.close()
