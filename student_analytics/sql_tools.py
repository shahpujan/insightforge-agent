
import json
import uuid
from pathlib import Path
from datetime import datetime, timezone

from sqlalchemy import inspect, text
from langchain_core.tools import tool
import sqlglot
from sqlglot import exp

from .db_connection import get_engine
from source_policy import require_source


BASE_DIR = Path(__file__).resolve().parent.parent
SQL_EVIDENCE_DIR = BASE_DIR / "data" / "sql_evidence"
UNIVERSITY_TABLES = {"students", "courses", "enrolments", "academic_results"}


@tool
def get_database_schema() -> str:
    """Get PostgreSQL table schemas, columns, and foreign keys."""

    scoped = require_source("database") is not None
    engine = get_engine()

    try:
        inspector = inspect(engine)
        schema_info = []

        for table_name in inspector.get_table_names():
            if scoped and table_name not in UNIVERSITY_TABLES:
                continue

            columns = inspector.get_columns(table_name)
            foreign_keys = inspector.get_foreign_keys(table_name)

            table_info = f"\nTable: {table_name}\n"

            for column in columns:
                table_info += (
                    f"  {column['name']} "
                    f"({column['type']})\n"
                )

            for fk in foreign_keys:
                table_info += (
                    f"  FK: {fk['constrained_columns']} "
                    f"-> {fk['referred_table']}."
                    f"{fk['referred_columns']}\n"
                )

            schema_info.append(table_info)

        return "\n".join(schema_info)

    finally:
        engine.dispose()


@tool
def execute_sql(query: str) -> str:
    """Execute a read-only PostgreSQL SELECT query,
    save the results as evidence and return the
    source ID with query results."""

    scoped = require_source("database") is not None
    try:
        statements = sqlglot.parse(query, read="postgres")

        if len(statements) != 1:
            return "Error: Only one SQL statement is allowed."

        statement = statements[0]
        # Keep the specialised database tool out of InsightForge's run tables.
        if scoped and statement is not None:
            aliases = {cte.alias.lower() for cte in statement.find_all(exp.CTE)}
            for table in statement.find_all(exp.Table):
                if not table.db and table.name.lower() in aliases:
                    continue
                if table.db not in ("", "public") or table.catalog or table.name.lower() not in UNIVERSITY_TABLES:
                    return "Error: Use only the university tables."

        if not isinstance(statement, exp.Select):
            return "Error: Only SELECT queries are allowed."

        if statement.find(exp.Anonymous):
            return "Error: Unapproved SQL functions are not allowed."

        # Reject SQL operations that could modify the database.
        forbidden = (
            exp.Insert,
            exp.Update,
            exp.Delete,
            exp.Drop,
            exp.Create,
            exp.Alter,
            exp.Command,
            exp.Into,
        )

        if any(statement.find(node_type) for node_type in forbidden):
            return "Error: SQL modification operations are not allowed."

        engine = get_engine()

        try:
            # PostgreSQL enforces read-only execution.
            with engine.connect() as conn:
                with conn.begin():
                    conn.execute(
                        text("SET TRANSACTION READ ONLY")
                    )
                    if scoped:
                        conn.execute(text("SET LOCAL search_path = public"))
                    conn.execute(
                        text("SET LOCAL statement_timeout = '5000ms'")
                    )

                    result = conn.execute(text(query))
                    rows = result.mappings().fetchmany(100)

                    records = [dict(row) for row in rows]

            # Generate a unique evidence reference
            source_id = uuid.uuid4().hex

            # Save SQL evidence
            evidence = {
                "source_id": source_id,
                "source_type": "database",
                "query": query,
                "rows": records,
                "row_count": len(records),
                "retrieved_at": datetime.now(
                    timezone.utc
                ).isoformat(),
            }

            SQL_EVIDENCE_DIR.mkdir(
                parents=True,
                exist_ok=True
            )

            file_path = SQL_EVIDENCE_DIR / f"{source_id}.json"

            with file_path.open("w", encoding="utf-8") as file:
                json.dump(
                    evidence,
                    file,
                    default=str,
                    indent=2
                )

            # Return evidence reference and results to specialist
            return json.dumps(
                {
                    "source_id": source_id,
                    "row_count": len(records),
                    "rows": records,
                },
                default=str
            )

        finally:
            engine.dispose()

    except Exception as e:
        return f"SQL execution error: {e}"


if __name__ == "__main__":

    query = """
        SELECT student_type, COUNT(*) AS total_students
        FROM students
        GROUP BY student_type
    """

    result = execute_sql.invoke({"query": query})

    print(result)
