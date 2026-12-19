
from contradiction_detector import find_contradictions

claims = [
    {
        "subject": "ABC University",
        "attribute": "scholarship_funding",
        "year": 2026,
        "value": 10000000,
        "unit": "AUD",
        "scope": "university-wide annual allocation",
        "qualifier": "exact",
        "source_id": "article_a",
    },
    {
        "subject": "ABC University",
        "attribute": "scholarship_funding",
        "year": 2026,
        "value": 15000000,
        "unit": "AUD",
        "scope": "university-wide annual allocation",
        "qualifier": "exact",
        "source_id": "article_b",
    },
    {
        "subject": "ABC University",
        "attribute": "scholarship_funding",
        "year": 2025,
        "value": 8000000,
        "unit": "AUD",
        "scope": "university-wide annual allocation",
        "qualifier": "exact",
        "source_id": "article_c",
    },
]

results = find_contradictions(claims)

assert len(results) == 1
assert results[0]["claim_a"]["source_id"] == "article_a"
assert results[0]["claim_b"]["source_id"] == "article_b"

print("Contradiction detection test passed")


from pathlib import Path
from contradiction_detector import load_saved_claims

# Path to your saved Entity Extractor JSON files
ENTITY_DIR = Path(__file__).resolve().parent / "data" / "entities"

# Load claims from existing JSON files
saved_claims = load_saved_claims(ENTITY_DIR)

print(f"Total saved claims loaded: {len(saved_claims)}")

# Check contradictions across saved claims
saved_conflicts = find_contradictions(saved_claims)

print(f"Potential contradictions found: {len(saved_conflicts)}")

for conflict in saved_conflicts:
    print(conflict)

