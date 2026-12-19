import json
from sqlalchemy import bindparam, text
from uuid import uuid4
from student_analytics.db_connection import get_engine

engine = get_engine()

# The persisted code determines the public message, never provider error text.
GUARDRAIL_ERRORS = {
    "INPUT_POLICY_FAILED": "The brief was blocked by the research safety policy.",
    "OUTPUT_POLICY_FAILED": "The report was blocked by the safety policy and was not published.",
    "INPUT_GUARDRAIL_FAILED": "The brief safety check could not be completed. Please retry later.",
    "OUTPUT_GUARDRAIL_FAILED": "The report safety check failed. No report was published.",
}

TERMINAL_STATUSES = (
    *GUARDRAIL_ERRORS,
    "COMPLETE", "FAILED", "RESEARCH_FAILED", "SYNTHESIS_FAILED",
    "WRITER_FAILED", "FACT_CHECK_FAILED", "CLARIFICATION_REQUIRED",
)

def get_research_status(run_id: str) -> dict | None:
    """Read the run and its tasks in one PostgreSQL snapshot."""
    sql = text("""
        SELECT CAST(run_id AS text) AS run_id, research_brief, status,
               needs_clarification, clarification_question, created_at, updated_at,
               COALESCE((
                   SELECT json_agg(task ORDER BY task.task_id)
                   FROM (
                       SELECT task_id, query, source_type, priority, time_horizon, status
                       FROM insightforge.research_tasks
                       WHERE run_id = :run_id
                   ) AS task
               ), '[]'::json) AS tasks
        FROM insightforge.research_runs
        WHERE run_id = :run_id
    """)
    with engine.connect() as conn:
        row = conn.execute(sql, {"run_id": run_id}).mappings().first()
        if row is None:
            return None
        result = dict(row)
        # The existing PostgreSQL constraint calls prior reports "memory".
        for task in result.get("tasks", []):
            if task["source_type"] == "memory":
                task["source_type"] = "prior_report"
        message = GUARDRAIL_ERRORS.get(result["status"]) or {
            "RESEARCH_FAILED": "Research could not collect usable evidence. Check the selected sources or revise your brief.",
            "SYNTHESIS_FAILED": "Research could not prepare usable evidence for a report. Check the selected sources or retry.",
            "WRITER_FAILED": "A grounded report could not be produced from the available evidence. Try more relevant sources or a narrower brief.",
        }.get(result["status"])
        if message:
            result["error_message"] = message
        return result


def create_research_run(research_brief: str) -> str:
    """Create a research run and return its unique run ID."""

    run_id = str(uuid4())

    sql = text("""
        INSERT INTO insightforge.research_runs (
            run_id,
            research_brief,
            status
        )
        VALUES (
            :run_id,
            :research_brief,
            'PLANNING'
        )
    """)

    with engine.begin() as conn:
        conn.execute(
            sql,
            {
                "run_id": run_id,
                "research_brief": research_brief
            }
        )

    return run_id

def save_research_tasks(
    run_id: str,
    sub_tasks: list[dict]
) -> None:
    """Save Planner-generated research subtasks to PostgreSQL."""

    sql = text("""
        INSERT INTO insightforge.research_tasks (
            run_id,
            task_id,
            query,
            content,
            source_type,
            time_horizon,
            priority,
            status
        )
        VALUES (
            :run_id,
            :task_id,
            :query,
            :content,
            :source_type,
            :time_horizon,
            :priority,
            'pending'
        )
    """)

    task_records = [
        {
            "run_id": run_id,
            "task_id": task["id"],
            "query": task["query"],
            "content": "",
            "source_type": "memory" if task["source_type"] == "prior_report" else task["source_type"],
            "time_horizon": task["time_horizon"],
            "priority": task["priority"],
        }
        for task in sub_tasks
    ]

    if not task_records:
        return

    with engine.begin() as conn:
        conn.execute(sql, task_records)

    print(
        f"Saved {len(task_records)} research tasks "
        f"for run {run_id}"
    )

def update_research_run_status(
    run_id: str,
    status: str,
    needs_clarification: bool = False,
    clarification_question: str | None = None
) -> None:
    """Update the status of an existing research run."""

    sql = text("""
        UPDATE insightforge.research_runs
        SET
            status = :status,
            needs_clarification = :needs_clarification,
            clarification_question = :clarification_question,
            updated_at = CURRENT_TIMESTAMP
        WHERE run_id = :run_id
          AND status NOT IN :terminal
    """).bindparams(bindparam("terminal", TERMINAL_STATUSES, expanding=True))

    with engine.begin() as conn:
        conn.execute(
            sql,
            {
                "run_id": run_id,
                "status": status,
                "needs_clarification": needs_clarification,
                "clarification_question": clarification_question,
            }
        )

def update_research_task_status(
    run_id: str,
    task_id: str,
    status: str,
    result: dict | None = None
) -> None:
    """Update an individual research task and its result."""

    sql = text("""
        UPDATE insightforge.research_tasks
        SET
            status = :status,
            content = :content
        WHERE run_id = :run_id
          AND task_id = :task_id
          AND status IN ('pending', 'in_progress')
    """)

    with engine.begin() as conn:
        conn.execute(
            sql,
            {
                "run_id": run_id,
                "task_id": task_id,
                "status": status,
                "content": json.dumps(result) if result else ""
            }
        )

def fail_unfinished_research_run(run_id: str, reason: str) -> None:
    """Atomically close an interrupted run without overwriting completed evidence."""
    # Previously only the run status changed; queued/running tasks stayed stale.
    # Terminal task updates above are conditional too, so a late worker-thread
    # status write cannot reopen a task after this transaction has closed it.
    with engine.begin() as conn:
        # Claim the active run first. A late failure must leave terminal runs alone.
        result = conn.execute(text("""
            UPDATE insightforge.research_runs
            SET status = CASE WHEN status IN ('PLANNING', 'RESEARCHING')
                              THEN 'RESEARCH_FAILED' ELSE 'FAILED' END,
                updated_at = CURRENT_TIMESTAMP
            WHERE run_id = :run_id AND status NOT IN :terminal
            RETURNING run_id
        """).bindparams(bindparam("terminal", TERMINAL_STATUSES, expanding=True)),
            {"run_id": run_id})
        if result.first() is None:
            return

        conn.execute(text("""
            UPDATE insightforge.research_tasks
            SET status = 'failed', content = :content
            WHERE run_id = :run_id AND status IN ('pending', 'in_progress')
        """), {"run_id": run_id, "content": json.dumps({
            "success": False, "delegation_verified": False,
            "source_ids": [], "error": reason,
        })})


if __name__ == "__main__":

    research_brief = (
        "Compare international student withdrawal rates "
        "with recent Australian research."
    )

    run_id = create_research_run(research_brief)

    print("Research run created successfully.")
    print(f"Run ID: {run_id}")
