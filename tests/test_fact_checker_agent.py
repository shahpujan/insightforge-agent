import json
import math
from pathlib import Path

from writer_schema import WriterReport

from fact_checker_agent import (
    fact_check_report,
    extract_claims
)


def test_fact_checker_pipeline():

    writer_output = json.loads(
        Path("writer_output.json").read_text(
            encoding="utf-8"
        )
    )

    report = WriterReport.model_validate(
        writer_output["structured_report"]
    )

    claims = extract_claims(report)

    # Run complete Fact-Checker
    result = fact_check_report(
        writer_output,
        seed=42
    )

    summary = result.verification_summary

    # Print individual verification results
    for verification in result.verification_results:

        print("\n" + "=" * 60)

        print("Claim ID:", verification.claim_id)
        print("Statement:", verification.statement)
        print("Evidence IDs:", verification.evidence_ids)
        print("Source IDs:", verification.source_ids)
        print("Similarity:", verification.similarity_score)
        print("Status:", verification.status)
        print("Reason:", verification.reason)

    # Print summary
    print("\nVERIFICATION SUMMARY")
    print("=" * 60)

    print(
        summary.model_dump_json(indent=2)
    )

    # Validate sampling
    expected_count = min(
        len(claims),
        max(5, math.ceil(len(claims) * 0.20))
    )

    assert summary.total_checked == expected_count

    assert len(result.verification_results) == expected_count

    # Validate summary
    assert summary.passed + summary.failed == summary.total_checked

    assert len(summary.unverified_claims) == summary.failed

    expected_pass_rate = round(
        summary.passed / summary.total_checked * 100, 2
    ) if summary.total_checked else 0.0

    assert summary.pass_rate == expected_pass_rate

    # Validate verification status
    for verification in result.verification_results:

        if verification.status == "VERIFIED":

            assert verification.similarity_score is not None
            assert verification.similarity_score >= 0.85

    # Validate Markdown annotations
    original_markdown = writer_output["markdown_report"]

    assert (
        result.markdown_report.count("[UNVERIFIED]")
        - original_markdown.count("[UNVERIFIED]")
        == summary.failed
    )

    assert (
        result.markdown_report.replace(" [UNVERIFIED]", "")
        == original_markdown.replace(" [UNVERIFIED]", "")
    )

    # Save final Fact-Checker output
    Path("fact_checker_output.json").write_text(
        result.model_dump_json(indent=2),
        encoding="utf-8"
    )

    Path("fact_checked_report.md").write_text(
        result.markdown_report,
        encoding="utf-8"
    )

    print("\nFACT-CHECKER PIPELINE TEST PASSED")

    if summary.pass_rate >= 80:
        print("Verification quality target: MET")
    else:
        print("Verification quality target: NOT MET")


if __name__ == "__main__":
    test_fact_checker_pipeline()