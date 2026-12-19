"""Writer-only evaluation. Explicit --live is required for provider calls."""
import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from test_writer_agent import run_writer_with_retries
import writer_snapshot as store
from synthesis_schema import EvidenceBundle
from writer_agent import write_report


# Fixed inputs keep comparisons reproducible across future research runs.
SAVED = {
    "automotive": "0e69eca7-af50-4cd7-9be6-20104ad6b3fc",
    "higher_education": "a72ce1e2-993a-474c-b663-cfaf3790a8ec",
}

# Fictional data, including all organisations, dates, figures and sources.
SYNTHETIC = {
    "banking": (
        "What changed in Example Bank's digital onboarding and branch use in 2025?",
        [("Onboarding", "Online account applications rose from 8,000 in 2024 to 9,200 in 2025."),
         ("Completion", "In 2025, 72% of online applicants completed identity verification."),
         ("Branch visits", "Branch visits fell by 6% in 2025. The cause was not measured.")]),
    "healthcare": (
        "How did Example Clinic's scheduling pilot affect attendance, waiting time and patient satisfaction?",
        [("Attendance", "Missed visits accounted for 9% of booked appointments during the 2025 pilot."),
         ("Waiting time", "The median scheduling delay fell from 12 days to 8 days during the pilot."),
         ("Patient satisfaction", None)]),
    "retail": (
        "Evaluate Example Retail's 2025 returns, delivery performance and loyalty programme.",
        [("Returns", "The operations log recorded a 12% online order return rate in 2025."),
         ("Delivery", "In 2025, 91% of domestic orders arrived on time."),
         ("Loyalty", "The retailer introduced loyalty rewards in May 2025. No sales impact was measured.")]),
}


def synthetic_inputs(name):
    brief, facts = SYNTHETIC[name]
    tasks, sections, sources = [], [], {}

    def source(key):
        sid = f"synthetic-{name}-{key}"
        sources[sid] = {"source_type": "web", "metadata": {
            "title": f"Synthetic {name} fixture {key}", "domain": f"{sid}.invalid"}}
        return sid

    for i, (theme, text) in enumerate(facts, 1):
        tasks.append(dict(id=f"T{i}", query=f"Assess {theme.lower()} using the supplied evidence.",
                          source_type="web_search", time_horizon="2025", priority=i))
        if not text:
            continue
        item = dict(entity=name, claim=text, evidence_excerpt=text, primary_source_id=source(i),
                    confidence="LOW", claim_date="2025")
        if name == "retail" and i == 1:
            other = source("audit")
            conflict = "The audit recorded a 15% return rate for the same online orders in 2025."
            item.update(conflict=True, conflicting_source_ids=[other], conflict_details="Unresolved rates",
                        source_evidence=[dict(source_id=other, claim=conflict, evidence_excerpt=conflict,
                                              role="conflicting", claim_date="2025")])
        sections.append(dict(theme=theme, confidence="LOW", evidence=[item]))
    return dict(research_brief="[SYNTHETIC] " + brief, research_tasks=tasks,
                evidence_bundle=EvidenceBundle.model_validate({"sections": sections}),
                source_lookup=sources, synthesis_metadata={"synthetic": True, "failed_sources": []})


def cases():
    yield from ((name, rid, store.load_writer_snapshot(rid)) for name, rid in SAVED.items())
    yield from ((name, "SYNTHETIC", synthetic_inputs(name)) for name in SYNTHETIC)


def evaluate(name, origin, inputs, model):
    attempts = []
    started = perf_counter()
    report, failure = None, None
    try:
        output = run_writer_with_retries(write_report, llm=model, on_attempt=attempts.append, **inputs)
        report = output["markdown_report"]
    except Exception as exc:
        # Keep a provider failure local to its brief. Do not serialize raw provider responses.
        failure = type(exc).__name__
    row = dict(name=name, origin=origin, brief=inputs["research_brief"], status="PASS" if report else "FAIL",
               attempts=len(attempts), history=attempts, failure=failure, final_report=report,
               seconds=round(perf_counter() - started, 3))
    for key in ("input_tokens", "output_tokens"):
        values = [a[key] for a in attempts]
        row[key] = sum(values) if values and all(isinstance(n, int) for n in values) else None
    # Count each original claim once even when a correction itself needed another edit.
    edits = {}
    removed = {}
    for attempt in attempts:
        deleted = []
        for edit in attempt["changes"]:
            label, index = edit["location"].rsplit(".", 1)
            original = int(index)
            for position in sorted(removed.get(label, [])):
                if position <= original:
                    original += 1
            edits[label, original] = edit["action"]
            if edit["action"] == "removed":
                deleted.append((label, original))
        for label, position in deleted:
            removed.setdefault(label, []).append(position)
    for action in ("corrected", "removed"):
        row[action] = list(edits.values()).count(action) if report else None
    return row


def run_batch(model, *, mode):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    directory = store.ROOT / "evaluations" / f"{mode}-{stamp}"
    directory.mkdir(mode=0o700, parents=True)
    print("Private evaluation directory:", directory)
    rows = []
    summary = [f"# Writer evaluation ({mode})", "",
               "Counts refer to distinct findings in accepted reports. A dash means unavailable.", "",
               "| Brief | Result | Attempts | Corrected | Removed | Tokens in / out | Seconds |",
               "|---|---|---:|---:|---:|---:|---:|"]
    details = []
    for name, origin, inputs in cases():
        row = store._private_data(evaluate(name, origin, inputs, model))
        rows.append(row)
        display = {key: value if value is not None else "—" for key, value in row.items()}
        summary.append("| {name} | {status} | {attempts} | {corrected} | {removed} | "
                       "{input_tokens} / {output_tokens} | {seconds} |".format(**display))
        details.extend(["", f"## {name}", "", row["brief"], "", f"Input: {origin}", ""])
        if row["final_report"]:
            filename = f"{name}.md"
            store._write(directory / filename, f"Evaluation only · {mode} · {origin}\n\n" + row["final_report"])
            details.append(f"[Final report]({filename})")
        else:
            details.append(f"Failed ({row['failure']}). No report published.")
        for attempt in row["history"]:
            details.extend(f"- Attempt {attempt['attempt']}: {error}" for error in attempt["errors"])
        # Persist each completed brief even if a later run is interrupted.
        store._write(directory / "results.json", json.dumps({"mode": mode, "results": rows},
                                                           ensure_ascii=False, indent=2))
        store._write(directory / "summary.md", "\n".join(summary + details))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Run five Writer evaluations using Groq")
    args = parser.parse_args()
    if not args.live:
        for name, origin, data in cases():
            print(name, origin, sum(len(s.evidence) for s in data["evidence_bundle"].sections), "findings")
    else:
        from dotenv import load_dotenv
        from langchain_groq import ChatGroq
        load_dotenv(Path(__file__).resolve().parents[1] / ".env")
        model = ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
                         temperature=0, max_tokens=16384)
        results = run_batch(model, mode="live")
        raise SystemExit(int(any(r["status"] != "PASS" for r in results)))
