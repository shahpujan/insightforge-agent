import asyncio
import json
from pathlib import Path
from pprint import pprint

from langgraph.graph import StateGraph, START, END

from workflow import (
    ResearchState,
    writer_node,
    fact_checker_node,
    complete_node,
)

from research_store import (
    create_research_run,
    update_research_run_status,
)

from entity_store import close_qdrant_client
from synthesis_schema import EvidenceBundle


# ==========================================
# 1. Saved Synthesis artifacts
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"

FIXTURE_RUN_ID = "d5ed15a3-cba6-4cf3-b2a5-0db7744dbc52"

EVIDENCE_PATH = (
    DATA_DIR /
    f"writer_sample_evidence_bundle_{FIXTURE_RUN_ID}.json"
)

METADATA_PATH = (
    DATA_DIR /
    f"synthesis_validation_{FIXTURE_RUN_ID}.json"
)


# ==========================================
# 2. Load existing Synthesis output
# ==========================================

def load_test_state() -> ResearchState:

    # Use the same research scenario as the standalone Writer test.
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

    validation_data = json.loads(
        METADATA_PATH.read_text(encoding="utf-8-sig")
    )
    assert validation_data["run_id"] == FIXTURE_RUN_ID

    evidence_bundle = EvidenceBundle.model_validate_json(
        EVIDENCE_PATH.read_text(encoding="utf-8-sig")
    )
    assert evidence_bundle.sections, "Saved Synthesis bundle contains no sections"

    source_ids = sorted({
        source_id
        for section in evidence_bundle.sections
        for item in section.evidence
        for source_id in [item.primary_source_id, *item.supporting_source_ids,
                          *item.conflicting_source_ids,
                          *[ref.source_id for ref in item.source_evidence]]
    })
    assert source_ids, "Saved Synthesis bundle contains no source IDs"
    assert set(source_ids).issubset(validation_data["source_ids"]), (
        "Bundle references sources outside the saved run"
    )

    return {
        "research_brief": research_brief,
        "sub_tasks": research_tasks,
        "research_results": [],
        "source_ids": source_ids,
        "evidence_bundle": evidence_bundle.model_dump(mode="json"),
        "synthesis_metadata": validation_data["synthesis_metadata"],
        "status": validation_data["status"],
        "writer_attempts": 0,
        "needs_clarification": False,
    }


# ==========================================
# 3. Build downstream integration graph
# ==========================================

def build_integration_graph():

    builder = StateGraph(ResearchState)

    builder.add_node("writer", writer_node)
    builder.add_node("fact_checker", fact_checker_node)
    builder.add_node("complete", complete_node)

    builder.add_edge(START, "writer")
    builder.add_edge("writer", "fact_checker")
    builder.add_edge("fact_checker", "complete")
    builder.add_edge("complete", END)

    return builder.compile()


# ==========================================
# 4. Validate final workflow output
# ==========================================

def validate_final_state(state: ResearchState):

    assert state["status"] == "COMPLETE"

    # Writer validation
    assert state["writer_output"]
    assert 1 <= state["writer_attempts"] <= 3

    writer_output = state["writer_output"]

    assert writer_output["structured_report"]
    assert writer_output["markdown_report"]
    assert writer_output["evidence_lookup"]

    # Fact-Checker validation
    assert state["fact_checker_output"]

    summary = state["verification_summary"]

    assert summary["total_checked"] > 0

    assert (
        summary["passed"] + summary["failed"]
        == summary["total_checked"]
    )

    expected_pass_rate = round(
        summary["passed"] / summary["total_checked"] * 100,
        2
    )

    assert abs(
        summary["pass_rate"] - expected_pass_rate
    ) < 0.01

    # Final report must be the fact-checked report
    assert (
        state["report"]
        == state["fact_checker_output"]["markdown_report"]
    )

    assert (
        state["report"].count("[UNVERIFIED]")
        == summary["failed"]
    )

    # Report persistence validation
    report_path = Path(state["report_path"])

    assert report_path.exists()

    saved_report = json.loads(
        report_path.read_text(encoding="utf-8")
    )

    assert saved_report["run_id"] == state["run_id"]

    assert (
        saved_report["markdown_report"]
        == state["report"]
    )

    assert (
        saved_report["verification_summary"]
        == summary
    )

    print("\nAll integration assertions passed.")


# ==========================================
# 5. Execute integration test
# ==========================================

async def main():

    try:

        test_state = load_test_state()

        # Create a new run instead of modifying
        # our previous successful Synthesis run.

        run_id = await asyncio.to_thread(
            create_research_run,
            test_state["research_brief"]
        )

        test_state["run_id"] = run_id

        await asyncio.to_thread(
            update_research_run_status,
            run_id,
            "SYNTHESIS_COMPLETED"
        )

        print("\n=== INTEGRATION TEST ===")
        print("Test run ID:", run_id)
        print("Evidence sources:", len(test_state["source_ids"]))

        integration_graph = build_integration_graph()

        print("\n=== EXECUTING WORKFLOW ===")

        final_state = await integration_graph.ainvoke(
            test_state
        )

        validate_final_state(final_state)

        print("\n=== INTEGRATION SUMMARY ===")

        pprint({
            "run_id": final_state["run_id"],
            "status": final_state["status"],
            "writer_attempts": final_state["writer_attempts"],
            "verification_summary": (
                final_state["verification_summary"]
            ),
            "report_path": final_state["report_path"],
        })

        print("\nINTEGRATION TEST PASSED")

    finally:
        close_qdrant_client()


if __name__ == "__main__":
    asyncio.run(main())
