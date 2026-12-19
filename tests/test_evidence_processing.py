from synthesis_agent import select_primary_claim


def test_select_highest_credibility():

    claim_lookup = {
        "C001": {
            "claim_id": "C001",
            "metadata": {
                "credibility_score": 0.75
            },
            "relevance_score": 0.95
        },
        "C002": {
            "claim_id": "C002",
            "metadata": {
                "credibility_score": 0.95
            },
            "relevance_score": 0.85
        },
        "C003": {
            "claim_id": "C003",
            "metadata": {
                "credibility_score": 0.85
            },
            "relevance_score": 0.90
        }
    }

    group = {
        "primary_claim_id": "C001",
        "duplicate_claim_ids": ["C002", "C003"],
        "conflicting_claim_ids": []
    }

    selected = select_primary_claim(
        group,
        claim_lookup
    )

    assert selected["claim_id"] == "C002"


def test_select_primary_with_computed_web_scores():
    # New: use the real deterministic rubric with the existing selection function.
    from credibility import assess_credibility
    lookup = {
        "C001": {"claim_id": "C001", "metadata": assess_credibility("https://shop.com.au", as_of="2026-12-03"), "relevance_score": .99},
        "C002": {"claim_id": "C002", "metadata": assess_credibility("https://education.gov.au", as_of="2026-12-03"), "relevance_score": .8},
        "C003": {"claim_id": "C003", "metadata": {}, "relevance_score": 1.0},
    }
    group = {"primary_claim_id": "C001", "duplicate_claim_ids": ["C002", "C003"], "conflicting_claim_ids": []}
    assert select_primary_claim(group, lookup)["claim_id"] == "C002"
