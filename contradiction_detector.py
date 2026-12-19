from decimal import Decimal, InvalidOperation
import json
from pathlib import Path



def normalize_text(value):
    return " ".join(value.casefold().split()) if isinstance(value, str) else ""


def detect_contradiction(claim_a: dict, claim_b: dict) -> bool:
    """Detect potential conflicts between complete, exact numeric claims."""

    context_fields = ("subject", "attribute", "year", "unit", "scope")

    for field in context_fields:
        if field not in claim_a or field not in claim_b:
            return False

    if not claim_a.get("source_id") or not claim_b.get("source_id"):
        return False

    if claim_a["source_id"] == claim_b["source_id"]:
        return False

    if claim_a.get("qualifier") != "exact":
        return False

    if claim_b.get("qualifier") != "exact":
        return False

    for field in ("subject", "attribute", "unit", "scope"):
        if not normalize_text(claim_a[field]):
            return False

        if normalize_text(claim_a[field]) != normalize_text(claim_b[field]):
            return False

    if claim_a["year"] != claim_b["year"]:
        return False

    try:
        value_a = Decimal(str(claim_a["value"]))
        value_b = Decimal(str(claim_b["value"]))
    except (KeyError, InvalidOperation, ValueError):
        return False

    if not value_a.is_finite() or not value_b.is_finite():
        return False

    return value_a != value_b


def find_contradictions(claims: list[dict]) -> list[dict]:
    """Compare claims from different sources."""

    contradictions = []

    for i in range(len(claims)):
        for j in range(i + 1, len(claims)):
            claim_a = claims[i]
            claim_b = claims[j]

            if detect_contradiction(claim_a, claim_b):
                contradictions.append({
                    "status": "potential_conflict",
                    "claim_a": claim_a,
                    "claim_b": claim_b,
                    "reason": (
                        "Same subject, metric, year, unit and scope, "
                        "but different exact values."
                    ),
                })

    return contradictions

# def load_saved_claims(entity_dir: Path) -> list[dict]:
#     """Read claims from previously saved entity graphs."""

#     all_claims = []

#     for file_path in entity_dir.glob("*.json"):
#         with file_path.open("r", encoding="utf-8") as file:
#             graph = json.load(file)

#         source_id = graph.get("source_id")

#         for claim in graph.get("claims", []):
#             if not isinstance(claim, dict):
#                 continue

#             if claim.get("source_id") != source_id:
#                 continue

#             all_claims.append(claim)

#     return all_claims

def load_saved_claims(entity_dir: Path) -> list[dict]:
    """Load unique claims from saved entity graphs."""

    all_claims = []
    seen = set()

    for file_path in entity_dir.glob("*.json"):
        with open(file_path, encoding="utf-8") as file:
            graph = json.load(file)

        source_id = graph.get("source_id")

        for claim in graph.get("claims", []):
            if not isinstance(claim, dict):
                continue

            if claim.get("source_id") != source_id:
                continue

            # Identify the same claim saved multiple times.
            claim_key = (
                claim.get("source_id"),
                normalize_text(claim.get("subject")),
                normalize_text(claim.get("attribute")),
                claim.get("year"),
                str(claim.get("value")),
                normalize_text(claim.get("unit")),
                normalize_text(claim.get("scope")),
                claim.get("qualifier"),
            )

            if claim_key in seen:
                continue

            seen.add(claim_key)
            all_claims.append(claim)

    return all_claims



# if __name__ == "__main__":
#     claims = [
#         {
#             "subject": "ABC University",
#             "attribute": "scholarship_funding",
#             "year": 2026,
#             "value": 10000000,
#             "unit": "AUD",
#             "source_id": "article_a"
#         },
#         {
#             "subject": "ABC University",
#             "attribute": "scholarship_funding",
#             "year": 2026,
#             "value": 15000000,
#             "unit": "AUD",
#             "source_id": "article_b"
#         },
#         {
#             "subject": "ABC University",
#             "attribute": "scholarship_funding",
#             "year": 2025,
#             "value": 8000000,
#             "unit": "AUD",
#             "source_id": "article_c"
#         }
#     ]

#     results = find_contradictions(claims)

#     print("Total potential contradictions:", len(results))

#     for result in results:
#         print(result["claim_a"]["source_id"])
#         print(result["claim_b"]["source_id"])
#         print(result["reason"])