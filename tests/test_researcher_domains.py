"""Manual integration test. Running this script uses real services and saves evidence."""

import asyncio
import json
import re
from contextvars import ContextVar
from time import perf_counter
from unittest.mock import patch


BRIEF = "Compare BYD and Tesla's electric vehicle market strategies in Europe during 2025."
QUERIES = [
    "Research BYD's European EV market strategy in 2025.",
    "Research Tesla's European EV market strategy in 2025.",
    "Research comparative analyses of BYD and Tesla's European EV strategies in 2025.",
    "Extract key entities and strategic elements from evidence gathered in T1–T3.",
]


def review_relevance(articles):
    """Keyword signals for manual review, not proof of semantic relevance."""
    print("\nSemantic review (heuristic only)")
    brands = {"T1": ("byd",), "T2": ("tesla",), "T3": ("byd", "tesla")}
    for task_id, names in brands.items():
        matches = []
        for sid, text in articles[task_id].items():
            if (all(name in text for name in names)
                    and re.search(r"\b(evs?|electric vehicles?|electric cars?|automotive|automakers?)\b", text)
                    and re.search(r"\b(europe|european|eu)\b", text)
                    and "2025" in text):
                matches.append(sid)
        print(task_id, "possible matches:", matches or "REVIEW REQUIRED")
    print("Check the linked articles for actual strategy coverage and comparison in T3.")


async def main():
    import workflow
    from research_store import (create_research_run, fail_unfinished_research_run,
                                get_research_status, save_research_tasks)
    from source_resolver import read_source

    tasks = [
        {"id": f"T{i}", "query": query, "time_horizon": "2025", "priority": i,
         "source_type": "web_search" if i < 4 else "entity_extraction"}
        for i, query in enumerate(QUERIES, 1)
    ]
    todos = [{"content": task["query"], "status": "pending"} for task in tasks]
    workflow.validate_task_graph(tasks, todos)

    # Observe the real task lifecycle and tool callbacks, including retries.
    original = workflow.run_research_task
    current_task = ContextVar("current_task", default="?")
    starts, ends, inputs = {}, {}, {}

    class TraceCollector(workflow.TaskEvidenceCollector):
        def __init__(self, agent_name):
            super().__init__(agent_name)
            self.route = f"{current_task.get()} -> {agent_name}"

        def on_tool_start(self, serialized, input_str, **kwargs):
            print(self.route, "->", (serialized or {}).get("name", "?"))
            return super().on_tool_start(serialized, input_str, **kwargs)

    async def timed(sub_task, run_id=None):
        tid = sub_task["id"]
        token = current_task.set(tid)
        inputs[tid] = list(sub_task.get("source_ids", []))
        starts[tid] = perf_counter()
        try:
            return await original(sub_task, run_id)
        finally:
            ends[tid] = perf_counter()
            print(f"{tid} elapsed: {ends[tid] - starts[tid]:.2f}s")
            current_task.reset(token)

    started = perf_counter()
    run_id = create_research_run(BRIEF)
    print("Run:", run_id, BRIEF)
    try:
        save_research_tasks(run_id, tasks)
        state: workflow.ResearchState = {
            "run_id": run_id, "research_brief": BRIEF, "status": "PLANNING",
            "sub_tasks": tasks, "todos": todos, "needs_clarification": False,
            "clarification_question": "", "research_results": [], "source_ids": [],
        }
        with patch.object(workflow, "run_research_task", timed), \
                patch.object(workflow, "TaskEvidenceCollector", TraceCollector):
            output = await workflow.researcher_node(state)
    except (Exception, asyncio.CancelledError):
        fail_unfinished_research_run(run_id, "Standalone Researcher test interrupted")
        raise
    finally:
        print(f"Total execution time (setup and Researcher): {perf_counter() - started:.2f}s")

    print("Final TODOs:", json.dumps(output["todos"], indent=2))
    saved = get_research_status(run_id)
    print("Database statuses:", {t["task_id"]: t["status"] for t in saved["tasks"]})
    articles = {"T1": {}, "T2": {}, "T3": {}}
    graphs = []
    for result in output["research_results"]:
        tid = result["task_id"]
        print(tid, result["agent"], result.get("error", "completed"), result.get("warnings", []))
        for sid in result["source_ids"]:
            source = read_source(sid)
            meta = source["metadata"]
            print(tid, sid, source["source_type"])
            assert source["status"] == "success", sid
            if tid == "T4":
                assert source["source_type"] == "entity_graph", sid
                print("Extracted from:", meta.get("source_id"))
                print(json.dumps(source["content"], indent=2, ensure_ascii=False))
                graphs.append(source)
            else:
                assert source["source_type"] == "web", sid
                title = meta.get("title") or ""
                print(title or "(no title)", meta.get("url") or meta.get("canonical_url") or "(no URL)")
                articles[tid][sid] = (title + " " + source["content"]).lower()

    review_relevance(articles)
    print("\nDeterministic checks")
    assert saved["status"] == output["status"] == "RESEARCH_COMPLETED", output["status"]
    assert [t["task_id"] for t in saved["tasks"]] == [t["id"] for t in tasks]
    assert all(t["status"] == "completed" for t in saved["tasks"])
    assert output["todos"] == [{**todo, "status": "completed"} for todo in todos]
    assert all(articles.values()), "Missing web evidence"
    assert starts["T4"] >= max(ends[tid] for tid in articles), "T4 started early"
    web_ids = {sid for sources in articles.values() for sid in sources}
    assert set(inputs["T4"]) == web_ids, "T4 received incorrect evidence"
    assert all(g["metadata"].get("source_id") in web_ids for g in graphs), "Unrelated graph"
    assert any(g["content"].get("entities") for g in graphs), "No entities extracted"
    print("Passed. Semantic relevance still requires manual review.")


if __name__ == "__main__":
    asyncio.run(main())
