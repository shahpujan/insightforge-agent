
import argparse
import asyncio
import json
import sys
from pathlib import Path
from time import perf_counter

# Support running this file directly from the project root or the tests folder.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
RUN_ID = "d5ed15a3-cba6-4cf3-b2a5-0db7744dbc52"
DATA_DIR = PROJECT_ROOT / "data"

# This is a manual live Writer test, not an automatic pytest/API invocation.
__test__ = False


def run_writer_with_retries(writer, *, validation_feedback="", on_attempt=None, **inputs):
    """Simulate orchestrator routing; Writer itself always makes one attempt."""
    from langchain_core.callbacks import get_usage_metadata_callback

    feedback = validation_feedback
    repair_state = {}
    for attempt in range(1, 4):
        started = perf_counter()
        errors = []
        try:
            # Includes both generation and grounding review, even on validation failure.
            with get_usage_metadata_callback() as usage:
                return writer(**inputs, validation_feedback=feedback, repair_state=repair_state)
        except ValueError as error:
            print(f"Writer attempt {attempt} failed validation: {error}")
            try:
                errors = json.loads(str(error))
            except json.JSONDecodeError:
                errors = [str(error)]
            if not isinstance(errors, list):
                errors = [str(error)]
            if attempt == 3:
                raise ValueError(f"Writer validation failed after 3 attempts: {error}") from error
            corrections = "\n".join(dict.fromkeys(str(e)[:500] for e in errors))
            feedback += f"\nAttempt {attempt}:\n{corrections[:2000]}"
        finally:
            totals = usage.usage_metadata.values()
            tokens = {key: sum(row[key] for row in totals) if totals else "unavailable"
                      for key in ("input_tokens", "output_tokens")}
            elapsed = perf_counter() - started
            if on_attempt:
                on_attempt({"attempt": attempt, "seconds": round(elapsed, 3), **tokens,
                            "errors": errors, "failed_claims": repair_state.get("targets", {}),
                            "changes": repair_state.get("changes", [])})
            print(f"Attempt {attempt}: {elapsed:.2f}s | {tokens}")


def replay_writer(run_id, *, check_only=False):
    """Replay only the Writer from the private snapshot. Never call the research graph."""
    from writer_snapshot import load_writer_snapshot, save_replay_report

    started = perf_counter()
    try:
        inputs = load_writer_snapshot(run_id)
        print(f"Loaded {len(inputs['research_tasks'])} tasks and {len(inputs['source_lookup'])} sources")
        if check_only:
            return
        import os
        from dotenv import load_dotenv
        from langchain_groq import ChatGroq
        from writer_agent import write_report

        load_dotenv(PROJECT_ROOT / ".env")
        llm = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
                       temperature=0, max_tokens=16384)
        result = run_writer_with_retries(write_report, llm=llm, **inputs)
        path = save_replay_report(run_id, result["markdown_report"])
        print(f"Writer replay succeeded. Saved {path}")
        return result
    finally:
        print(f"Total elapsed: {perf_counter() - started:.2f}s")


async def test_writer_agent():

    import os
    from dotenv import load_dotenv
    from langchain_groq import ChatGroq
    from synthesis_schema import EvidenceBundle
    from source_resolver import read_source
    from writer_agent import write_report
    from writer_schema import WriterReport

    load_dotenv(PROJECT_ROOT / ".env")
    llm = ChatGroq(
        model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        temperature=0,
        max_tokens=16384,
    )

    # 1. Reuse the research brief and substantive tasks from workflow.py's
    # existing standalone research scenario. Entity extraction is preprocessing,
    # not a report section. Do not execute workflow, Planner or Researcher.
    research_brief = (
        "Research international student retention in Australian universities."
    )
    research_tasks = [
        {"id": "T1", "query": "Analyse international student withdrawal rates in the university database for 2025.",
         "source_type": "database", "time_horizon": "2025", "priority": 1},
        {"id": "T2", "query": "Research Australian international student retention and withdrawal trends.",
         "source_type": "web_search", "time_horizon": "2021-2026", "priority": 2},
        {"id": "T3", "query": "Find evidence about student retention and withdrawals in uploaded PDFs.",
         "source_type": "uploaded_pdf", "time_horizon": "2021-2026", "priority": 3},
    ]

    # 2. Load the actual saved Synthesis output without rerunning Synthesis.
    validation = json.loads(
        (DATA_DIR / f"synthesis_validation_{RUN_ID}.json").read_text(encoding="utf-8-sig")
    )
    assert validation["run_id"] == RUN_ID
    evidence_bundle = EvidenceBundle.model_validate_json(
        (DATA_DIR / f"writer_sample_evidence_bundle_{RUN_ID}.json").read_text(encoding="utf-8-sig")
    )
    assert evidence_bundle.sections, "Saved Synthesis bundle contains no sections"

    # 3. Resolve only sources actually referenced by the final bundle, not all
    # research sources/graphs (some were omitted during the original Synthesis).
    source_ids = sorted({
        source_id
        for section in evidence_bundle.sections
        for item in section.evidence
        for source_id in [item.primary_source_id, *item.supporting_source_ids,
                          *item.conflicting_source_ids,
                          *[ref.source_id for ref in item.source_evidence]]
    })
    assert source_ids, "Saved Synthesis bundle contains no source IDs"
    assert set(source_ids).issubset(validation["source_ids"]), "Bundle references sources outside the saved run"
    limitations = validation.get("limitations", [])
    print(f"Using saved Synthesis run: {RUN_ID}")
    print(f"Referenced sources: {len(source_ids)}")
    for limitation in limitations:
        print(f"Saved bundle limitation: {limitation}")

    # 4. Build source lookup

    source_lookup = {}

    for source_id in source_ids:

        source = await asyncio.to_thread(
            read_source, source_id
        )

        if source.get("status") != "success":
            raise ValueError(
                f"Cannot resolve source: {source_id}"
            )

        source_lookup[source_id] = source
        # The resolver calls the PDF filename 'source'; Writer expects 'filename'.
        if source.get("source_type") == "pdf_chunk":
            metadata = source.setdefault("metadata", {})
            metadata.setdefault("filename", metadata.get("source"))
            metadata.setdefault("chunk_id", source_id)

    # 5. Invoke the Writer Agent

    writer_result = run_writer_with_retries(
        write_report,
        llm=llm,
        evidence_bundle=evidence_bundle,
        research_brief=research_brief,
        research_tasks=research_tasks,
        source_lookup=source_lookup,
        validation_feedback=(
            # JSON mode requires an explicit JSON instruction in the messages.
            "Return only a valid JSON object matching this JSON schema: "
            + json.dumps(WriterReport.model_json_schema(), ensure_ascii=False)
            + "\nKnown limitations from the saved Synthesis validation record: "
            + json.dumps(limitations, ensure_ascii=False)
            + " Report these gaps where relevant. Do not reconstruct omitted findings "
              "or use numbers from this feedback as report evidence."
        ),
    )

    # 6. Retrieve Writer output

    report = writer_result["structured_report"]
    markdown = writer_result["markdown_report"]
    evidence_lookup = writer_result["evidence_lookup"]

    # 7. Validate executive summary length

    summary = " ".join(
        claim["statement"]
        for claim in report["executive_summary"]
    )

    word_count = len(summary.split())

    assert word_count <= 150, (
        f"Executive summary exceeds 150 words: "
        f"{word_count}"
    )

    # 8. Validate evidence references

    claims = list(report["executive_summary"])

    for section in report["sections"]:
        claims.extend(section["claims"])

    assert claims, "Writer returned no claims"

    for claim in claims:

        assert claim["evidence_ids"], (
            f"Missing evidence: {claim['statement']}"
        )

        for evidence_id in claim["evidence_ids"]:

            assert evidence_id in evidence_lookup, (
                f"Invalid evidence ID: {evidence_id}"
            )

    # 9. Validate Markdown structure

    assert "# Executive Summary" in markdown
    assert "## Gaps & Limitations" in markdown
    assert "[Source:" in markdown

    # 10. Display results

    print("\n===== WRITER REPORT =====\n")
    print(markdown)

    print("\n===== WRITER METADATA =====\n")
    print(json.dumps(
        writer_result["writer_metadata"],
        indent=2,
        default=str
    ))

    print("\n===== TEST RESULTS =====\n")
    print(f"Executive summary words: {word_count}")
    print(f"Total claims: {len(claims)}")
    print(f"Available evidence: {len(evidence_lookup)}")
    print("All automated assertions passed")

    # 11. Save output for manual review

    (PROJECT_ROOT / "writer_report.md").write_text(
        markdown,
        encoding="utf-8"
    )

    (PROJECT_ROOT / "writer_output.json").write_text(
        json.dumps(
            writer_result,
            indent=2,
            ensure_ascii=False,
            default=str
        ),
        encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run a private Writer replay or the original sample test")
    parser.add_argument("--run-id", help="UUID of a run with a saved Writer input")
    parser.add_argument("--check-only", action="store_true", help="Validate snapshot offline without a model")
    args = parser.parse_args()
    if args.check_only and not args.run_id:
        parser.error("--check-only requires --run-id")
    if args.run_id is not None:
        replay_writer(args.run_id, check_only=args.check_only)
    else:
        asyncio.run(test_writer_agent())
