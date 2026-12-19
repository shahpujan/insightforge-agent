"""Private stage replay. Read existing receipts without restarting or publishing a run."""
import argparse
import asyncio
import json
from datetime import datetime, timezone
from uuid import UUID

from writer_snapshot import _private_data, _write, run_directory


def save_stage(run_id, stage, data):
    directory = run_directory(run_id)
    record = {"run_id": directory.name, "timestamp": datetime.now(timezone.utc).isoformat(), **data}
    _write(directory / f"{stage}.json", json.dumps(_private_data(record), ensure_ascii=False, default=str))


def load_stage(run_id, stage):
    directory = run_directory(run_id)
    path = directory / f"{stage}.json"
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"No {stage} snapshot. Replay Synthesis first for historical runs.")
    record = json.loads(path.read_text(encoding="utf-8"))
    if record["run_id"] != directory.name:
        raise ValueError("Snapshot run mismatch")
    return record


def load_receipts(run_id):
    # PostgreSQL already persists the authorized IDs, including for pre-snapshot runs.
    from sqlalchemy import text
    from research_store import engine, get_research_status

    state = get_research_status(run_id)
    if not state:
        raise ValueError("Unknown run")
    tasks = [{**t, "id": t["task_id"]} for t in state["tasks"]]
    with engine.connect() as conn:
        rows = conn.execute(text("""
            SELECT task_id, content FROM insightforge.research_tasks
            WHERE run_id = :id AND status = 'completed' ORDER BY task_id
        """), {"id": run_id})
        results = {}
        for task_id, content in rows:
            result = json.loads(content) if isinstance(content, str) else content
            if result.get("success") and result.get("task_id") == task_id:
                results[task_id] = result
    return state["research_brief"], tasks, results


async def replay(stage, run_id, check_only=False):
    from source_resolver import read_source
    brief, tasks, results = load_receipts(run_id)
    originals, graphs = [], []
    for task in tasks:
        target = graphs if task["source_type"] == "entity_extraction" else originals
        target.extend(results.get(task["id"], {}).get("source_ids", []))
    originals = list(dict.fromkeys(originals))
    if not originals:
        raise ValueError("No successful evidence receipts")
    if stage == "reduce":
        snapshot = load_stage(run_id, "reduce_input")
        mapped = snapshot["mapped_evidence"]
        if any(item["source_id"] not in originals for item in mapped):
            raise ValueError("Unrelated Map source")
        graphs = snapshot["entity_graph_ids"]
        print("Saved claims:", sum(len(item["claims"]) for item in mapped))
    else:
        for sid in originals:
            source = read_source(sid)
            if source["status"] != "success" or source["source_type"] == "entity_graph":
                raise ValueError(f"Unavailable original: {sid}")
    for gid in graphs:
        graph = read_source(gid)
        if graph.get("source_type") != "entity_graph" or graph["metadata"]["source_id"] not in originals:
            raise ValueError("Unrelated entity graph")
    print(f"{stage}: {len(originals)} originals, {len(graphs)} graphs")
    if check_only:
        return
    if stage == "entity":
        from workflow import extract_sources
        from source_policy import DERIVED_EVIDENCE, source_scope
        task = next((t for t in tasks if t["source_type"] == "entity_extraction"), None)
        if not task:
            raise ValueError("No entity task for this run")
        with source_scope(DERIVED_EVIDENCE, originals):
            output = await extract_sources({**task, "source_ids": originals})
        print("Saved graphs:", len(output["source_ids"]), "Failures:", len(output["failed_sources"]))
    elif stage == "synthesis":
        from synthesis_agent import synthesize_sources
        output = await synthesize_sources(originals + graphs, brief, run_id=run_id,
                                          research_tasks=tasks, research_results=list(results.values()))
    else:
        from synthesis_agent import reduce_claims
        output = reduce_claims(mapped, graphs, snapshot["research_brief"])
    save_stage(run_id, stage + "_replay", output)
    if stage == "entity" and not output["source_ids"]:
        raise ValueError("No persisted graphs. See private entity_replay.json for failures.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["entity", "synthesis", "reduce"])
    parser.add_argument("--run-id", type=UUID, required=True)
    parser.add_argument("--check-only", action="store_true", help="Validate inputs without invoking models")
    args = parser.parse_args()
    asyncio.run(replay(args.stage, str(args.run_id), args.check_only))
