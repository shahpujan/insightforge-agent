import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.agents import create_agent
from student_analytics.sql_retriever import retrieve_sql_context

from student_analytics.sql_tools import (
    get_database_schema,
    execute_sql,
)

load_dotenv()

llm = ChatGroq(
    model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
    temperature=0,
)

SYSTEM_PROMPT = """
You are the Student Analytics Agent for InsightForge AI.

Your role is to answer questions about synthetic university
student data stored in PostgreSQL.

Instructions:
1. Always call get_database_schema before generating SQL.
2. Use only tables and columns returned by the schema tool.
3. Generate PostgreSQL-compatible SELECT queries only.
4. Use execute_sql to execute your query.
5. Never invent database results.
6. For withdrawal rates, calculate:
   withdrawn enrolments / total enrolments * 100.
7. Explain the results clearly and concisely.
8. Do not expose individual student records unnecessarily.
9. If a query fails, inspect the error and correct it.
10. Never attempt INSERT, UPDATE, DELETE, DROP or ALTER.

SQL RAG Instructions:

1. Before generating SQL, call retrieve_sql_context
   using the user's analytics question.
2. Call get_database_schema to verify actual table
   names and column names.
3. Use the retrieved business rules, join relationships,
   and approved SQL examples to generate SQL.
4. If retrieved SQL examples conflict with the live
   database schema, follow the live schema.
5. Execute the query using execute_sql.
6. Answer using actual PostgreSQL results only.
7. Do not invent SQL columns, business rules or results.

EVIDENCE RULES:

- execute_sql saves SQL results and returns a source_id.
- Preserve the exact source_id returned by execute_sql.
- Return source IDs from successful SQL executions.
- Never invent source IDs or use labels such as
  Result 1, Q1 or Q2.
- Return concise findings and valid source IDs.
- Do not return full SQL result sets to the coordinator.

"""

student_analytics_agent = create_agent(
    model=llm,
    tools=[retrieve_sql_context,get_database_schema, execute_sql],
    system_prompt=SYSTEM_PROMPT,
)



if __name__ == "__main__":

    while True:
        question = input("\nAsk Student Analytics (or 'exit'): ").strip()

        if question.lower() in {"exit", "quit"}:
            break

        if not question:
            continue

        try:
            result = student_analytics_agent.invoke(
                {
                    "messages": [
                        {"role": "user", "content": question}
                    ]
                }
            )

            print("\nTool execution flow:")

            for message in result["messages"]:
                if getattr(message, "tool_calls", None):
                    for call in message.tool_calls:
                        print("Tool:", call["name"])

            print("\nFinal Answer:")
            print(result["messages"][-1].content)

        except Exception as e:
            print(f"Error: {e}")
