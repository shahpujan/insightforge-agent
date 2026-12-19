import os
from typing import Annotated, Literal, TypedDict
from operator import add
import json
import re
import asyncio
from threading import Lock
from langchain_core.callbacks import BaseCallbackHandler

# LangChain
from langchain_core.messages import HumanMessage

# LangGraph
from langgraph.graph import StateGraph, START, END
from langgraph.errors import GraphRecursionError
from langgraph.types import Send
from datetime import date

from langchain_groq import ChatGroq
from writer_agent import write_report
from writer_snapshot import save_writer_snapshot
from memory_store import get_planner_memory, serialize_planner_memory, count_planner_memory_tokens
from synthesis_schema import EvidenceBundle

# InsightForge
from source_resolver import source_exists, read_source
from source_policy import DERIVED_EVIDENCE, SourceType, source_scope, require_source, validate_sources
from deep_agent import insightforge_planner,ResearchSubTask,MAX_RESEARCH_TASKS
from research_store import (create_research_run,save_research_tasks, update_research_run_status,update_research_task_status,
)
from deep_agent import insightforge_research_executor
from research_store import fail_unfinished_research_run

# Async import already present above; avoid duplicate import.
# import asyncio
from groq import BadRequestError

from fact_checker_agent import fact_check_report

from pathlib import Path

# class ResearchSubTask(TypedDict):
#     id: str
#     query: str
#     source_type: Literal[
#         "web_search",
#         "uploaded_pdf",
#         "memory",
#         "database"
#     ]
#     time_horizon: str
#     priority: int

# class ResearchState(TypedDict, total=False):
#     run_id: str
#     research_brief: str
#     sub_tasks: list[ResearchSubTask]
#     research_results: list[dict]
#     status: Literal[
#         "PLANNING",
#         "RESEARCHING",
#         "SYNTHESIZING",
#         "WRITING",
#         "FACT_CHECKING",
#         "COMPLETE",
#         "CLARIFICATION_REQUIRED",
#         "FAILED"
#     ]
#     source_ids: Annotated[list[str], add]
#     todos: list[dict]
#     needs_clarification: bool
#     clarification_question: str
#     evidence_bundle: str
#     report: str
class ResearchState(TypedDict, total=False):
    selected_sources: list[SourceType]
    document_ids: list[str]
    prior_report_ids: list[str]
    run_id: str
    research_brief: str
    sub_tasks: list[ResearchSubTask]
    research_results: list[dict]

    status: Literal[
        "PLANNING",
        "RESEARCHING",
        "RESEARCH_COMPLETED",
        "RESEARCH_PARTIAL",
        "RESEARCH_FAILED",
        "SYNTHESIZING",
        "SYNTHESIS_COMPLETED",
        "SYNTHESIS_PARTIAL",
        "SYNTHESIS_FAILED",
        "WRITING",
        "WRITER_COMPLETED",
        "WRITER_FAILED",
        "FACT_CHECKING",
        "FACT_CHECK_COMPLETED",
        "FACT_CHECK_FAILED",
        "INPUT_POLICY_FAILED",
        "OUTPUT_POLICY_FAILED",
        "INPUT_GUARDRAIL_FAILED",
        "OUTPUT_GUARDRAIL_FAILED",
        "COMPLETE",
        "CLARIFICATION_REQUIRED",
        "FAILED",
        
    ]

    source_ids: list[str]
    todos: list[dict]
    needs_clarification: bool
    clarification_question: str
    # New: validated compact bundle for the future Writer; no raw Map corpus.
    evidence_bundle: dict
    entity_graph_ids: list[str]
    synthesis_metadata: dict
    report: str
    # Writer output
    writer_output: dict
    writer_attempts: int

    # Fact-Checker output
    fact_checker_output: dict
    verification_summary: dict

    # Final report
    report_path: str
# ==============================
# Node Functions
# ==============================

def initialize_run_node(state: ResearchState) -> dict:
    run_id = state.get("run_id") or create_research_run(state["research_brief"])

    return {
        "run_id": run_id,
        "status": "PLANNING",
    }


async def _guardrail(state: ResearchState, stage: str) -> dict:
    # Only send the brief or final checked Markdown, never the full research state.
    try:
        from guardrail_service import check_input, check_output
        if stage == "INPUT":
            check, content = check_input, state["research_brief"]
        else:
            check, content = check_output, state["report"]
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Missing guardrail content")
        allowed = await asyncio.wait_for(check(content), timeout=60)
        if allowed is True:
            return {"status": state["status"]}
        status = f"{stage}_POLICY_FAILED" if allowed is False else f"{stage}_GUARDRAIL_FAILED"
    except asyncio.CancelledError:
        await asyncio.to_thread(update_research_run_status, state["run_id"], f"{stage}_GUARDRAIL_FAILED")
        raise
    except Exception:
        status = f"{stage}_GUARDRAIL_FAILED"

    await asyncio.to_thread(update_research_run_status, state["run_id"], status)
    result = {"status": status}
    if stage == "OUTPUT":
        # Do not return a blocked draft to API or scheduled callers.
        result.update(report="", writer_output={}, fact_checker_output={})
    return result


async def input_guardrail_node(state: ResearchState) -> dict:
    return await _guardrail(state, "INPUT")


async def output_guardrail_node(state: ResearchState) -> dict:
    return await _guardrail(state, "OUTPUT")


def validate_task_graph(
    sub_tasks: list[ResearchSubTask],
    todos: list[dict]
) -> None:

    allowed_sources = {
        "prior_report",
        "web_search",
        "uploaded_pdf",
        # "memory",  # No registered specialist; reject it during planning.
        "database",
        "entity_extraction"
    }

    if not 3 <= len(sub_tasks) <= MAX_RESEARCH_TASKS:
        raise ValueError(f"Planner must generate 3-{MAX_RESEARCH_TASKS} tasks.")

    task_ids = set()

    for task in sub_tasks:

        if not task["id"].strip():
            raise ValueError("Task ID cannot be empty.")

        if task["id"] in task_ids:
            raise ValueError("Duplicate task ID.")

        task_ids.add(task["id"])

        if task["source_type"] not in allowed_sources:
            raise ValueError("Invalid source type.")

        if not task["query"].strip():
            raise ValueError("Research query cannot be empty.")

        if not task["time_horizon"].strip():
            raise ValueError("Time horizon cannot be empty.")

        if not 1 <= task["priority"] <= 6:
            raise ValueError("Invalid task priority.")

    if len(todos) != len(sub_tasks):
        raise ValueError("TODO and research task counts do not match.")

    for todo in todos:
        if todo["status"] != "pending":
            raise ValueError("Initial task status must be pending.")

    print("Task graph validation successful.")



# Frontend validation exposed Groq tool-name errors before the Planner returned.
# Retry only the model invocation, never task validation or database writes.
def _invoke_planner_with_retry(inputs: dict) -> dict:
    from time import sleep

    max_retries = 2
    for attempt in range(max_retries + 1):
        try:
            # Planning never needs to execute specialist data tools.
            with source_scope("planning"):
                result = insightforge_planner.invoke(inputs)
            graph = result.get("structured_response") or {}
            tasks = graph.get("sub_tasks") or []
            if (attempt == max_retries or graph.get("needs_clarification") or not tasks
                    or len(result.get("todos") or []) == len(tasks)):
                return result

            inputs = {"messages": [*inputs["messages"], HumanMessage(content=(
                "The TODO count did not match the research subtasks. For a clear brief, "
                "call write_todos first with exactly one pending TODO per subtask, "
                "in the same order, then return ResearchTaskGraph."
            ))]}
            sleep(2 ** attempt)
        except BadRequestError as exc:
            body = exc.body or {}
            error = body.get("error", body) if isinstance(body, dict) else {}
            code = error.get("code") if isinstance(error, dict) else None
            if code not in {"tool_use_failed", "output_parse_failed"} or attempt == max_retries:
                raise

            if attempt == 0:
                inputs = {"messages": [*inputs["messages"], HumanMessage(content=(
                    "The previous structured tool call was rejected. Use the exact "
                    "case-sensitive tool name ResearchTaskGraph. Follow the original "
                    "clarification and pending TODO requirements."
                ))]}
            sleep(2 ** attempt)


def planner_node(state: ResearchState) -> dict:

    print("\n=== EXECUTING PLANNER NODE ===")

    history = ""
    try:
        research_brief = state["research_brief"]
        current_date = date.today().isoformat()
        sources = state.get("selected_sources")
        scope = ("Enabled sources: " + ", ".join(sources) + ". Use only these sources. "
                 "Entity extraction may only process collected evidence. "
                 "Ask for clarification if the sources are insufficient.\n" if sources is not None else "")

        # Selection is known at planning time. The Researcher retrieves the content later.
        if "uploaded_pdf" in (sources or []) and state.get("document_ids"):
            scope += (f"Uploaded PDFs already selected: {len(state['document_ids'])}. "
                      "The Document Reader will retrieve them during research. "
                      "Do not ask for an upload, file IDs or pasted text just because content "
                      "is absent here. Clarify genuine ambiguity or source limitations only.\n")
        if "prior_report" in (sources or []) and state.get("prior_report_ids"):
            scope += (f"Prior reports already selected: {len(state['prior_report_ids'])}. "
                      "Research can retrieve these even when summaries are absent.\n")

        # Prepare optional memory once. Retries reuse the same messages.
        summaries = get_planner_memory(state)
        history = serialize_planner_memory(summaries)
        print(f"Planner memory: summaries={len(summaries)}, tokens={count_planner_memory_tokens(history)}")
        history_messages = [HumanMessage(content=history)] if history else []

        # STEP 1: Invoke the DeepAgents Planner
        result = _invoke_planner_with_retry(
            {
                "messages": [
                    *history_messages,
                    HumanMessage(
                        content=(
                            "MODE: PLANNING\n"
                            f"Current date: {current_date}\n"
                            f"Research brief: {research_brief}\n"
                            f"{scope}"
                            "Assess whether clarification is required. "
                            "If clarification is required, return it using "
                            "the ResearchTaskGraph structured output tool. "
                            "Otherwise, generate a typed research task graph "
                            "and initialise TODO statuses as pending. "
                            "Always use the structured output tool. "
                            "Do not respond in natural language. "
                            "Do not execute any research tasks."
                        )
                    )
                ]
            }
        )

        # STEP 2: Extract Planner output
        todos = result.get("todos", [])
        task_graph = result.get("structured_response")

        # Validate before accessing task graph fields
        if task_graph is None:
            raise ValueError(
                "Planner did not return a task graph."
            )

        needs_clarification = task_graph["needs_clarification"]
        clarification_question = task_graph["clarification_question"]
        sub_tasks = task_graph["sub_tasks"]

        # STEP 3: Debug output
        print("\n===== PLANNER DEBUG =====")
        print("Number of subtasks:", len(sub_tasks))
        print("Number of TODOs:", len(todos))
        if not history:
            print("Subtasks:", sub_tasks)
            print("TODOs:", todos)
        print("=========================\n")

        # An out-of-scope plan uses the same clarification route as a vague brief.
        if not needs_clarification:
            validate_task_graph(sub_tasks, todos)
            try:
                validate_sources(state, sub_tasks)
            except ValueError:
                needs_clarification = True
                clarification_question = "Could you narrow the brief or select additional sources to answer it?"
                sub_tasks, todos = [], []

        # STEP 4: Handle vague research briefs
        if needs_clarification:

            if (
                not clarification_question.strip()
                or sub_tasks
                or todos
            ):
                raise ValueError(
                    "Invalid clarification response."
                )

            update_research_run_status(
                run_id=state["run_id"],
                status="CLARIFICATION_REQUIRED",
                needs_clarification=True,
                clarification_question=clarification_question
            )

            if not history:
                print("Clarification required:", clarification_question)

            return {
                "status": "CLARIFICATION_REQUIRED",
                "needs_clarification": True,
                "clarification_question": clarification_question,
                "sub_tasks": [],
                "todos": []
            }

        # Save only validated, in-scope tasks to PostgreSQL.
        save_research_tasks(
            run_id=state["run_id"],
            sub_tasks=sub_tasks
        )

        # STEP 7: Return Planner state
        return {
            "status": "PLANNING",
            "needs_clarification": False,
            "clarification_question": "",
            "todos": todos,
            "sub_tasks": sub_tasks
        }

    except Exception as e:

        print("Planner failed:", type(e).__name__ if history else str(e))

        # Mark the research run as FAILED in PostgreSQL
        try:
            update_research_run_status(
                run_id=state["run_id"],
                status="FAILED"
            )
        except Exception as db_error:
            print(f"Could not update failed run: {db_error}")

        # Preserve the original exception
        raise

SOURCE_AGENT_MAP = {
    "prior_report": "saved_reports",
    "database": "student_analytics_agent",
    "web_search": "web_search_agent",
    "uploaded_pdf": "document_reader_agent",
    "entity_extraction": "entity_extractor_agent",
}


def extract_pdf_chunk_ids(tool_content: str) -> list[str]:
    """Extract PDF chunk IDs from specialist output."""

    ids = re.findall(
        r"\b[a-f0-9]{16}\b",
        tool_content,
        flags=re.IGNORECASE,
    )

    return list(dict.fromkeys(ids))



# Previous: def execute_research_task(sub_task: dict) -> dict:
# Async: allow concurrent specialist calls without blocking the event loop.
class TaskEvidenceCollector(BaseCallbackHandler):
    """Collect exact references from tools, separately for each task attempt."""

    raise_error = True

    def __init__(self, agent_name: str):
        self.tool_name = {
            "document_reader_agent": "search_documents",
            "web_search_agent": "fetch_article",
            "student_analytics_agent": "execute_sql",
            "entity_extractor_agent": "save_entity_graph",
        }[agent_name]
        self.source_ids = []
        self.delegations = []
        self.warnings = []
        self.save_attempts = 0
        self.save_error = None
        self._runs = set()
        self._lock = Lock()

    def on_tool_start(self, serialized, input_str, *, run_id, **kwargs):
        # On recursion exhaustion there is no final message list to verify delegation.
        if (serialized or {}).get("name") == "task":
            with self._lock:
                self.delegations.append((kwargs.get("inputs") or {}).get("subagent_type"))
        if (serialized or {}).get("name") == self.tool_name:
            with self._lock:
                self._runs.add(run_id)
                if self.tool_name == "save_entity_graph":
                    self.save_attempts += 1

    def on_tool_error(self, error, *, run_id, **kwargs):
        with self._lock:
            if run_id in self._runs and self.tool_name == "save_entity_graph":
                self.save_error = type(error).__name__
            self._runs.discard(run_id)

    def on_tool_end(self, output, *, run_id, **kwargs):
        with self._lock:
            if run_id not in self._runs:
                return
            self._runs.remove(run_id)
            if getattr(output, "status", None) == "error":
                return
            payload = getattr(output, "content", output)
            if isinstance(payload, str):
                try:
                    payload = json.loads(payload)
                except json.JSONDecodeError:
                    return  # SQL errors are plain text, not evidence receipts.
            if not isinstance(payload, dict):
                return
            if self.tool_name == "save_entity_graph" and payload.get("status") == "error":
                self.save_error = ("graph JSON persistence failed" if payload.get("json_persistence")
                                   else "source unavailable or unauthorized")
            ids = []
            if self.tool_name == "search_documents":
                if payload.get("status") == "error":
                    return
                ids = [chunk.get("chunk_id") for chunk in payload.get("chunks", [])]
            elif self.tool_name == "execute_sql" and isinstance(payload.get("rows"), list):
                ids = [payload.get("source_id")]
            elif self.tool_name == "fetch_article" and payload.get("status") == "saved":
                ids = [payload.get("source_id")]  # Includes cached fetch receipts.
            elif (self.tool_name == "save_entity_graph" and payload.get("status") == "saved"
                  and payload.get("json_persistence", {}).get("status") == "saved"):
                ids = [payload.get("graph_id")]  # Never substitute the input evidence ID.
                for stage in ("qdrant_indexing", "contradiction_detection"):
                    detail = payload.get(stage, {})
                    if detail.get("status") == "error":
                        self.warnings.append(f"{ids[0]}: {stage}: {detail.get('message')}")
            for source_id in ids:
                if isinstance(source_id, str) and source_id not in self.source_ids:
                    self.source_ids.append(source_id)


async def execute_research_task(sub_task: dict) -> dict:

    task_id = sub_task["id"]
    source_type = sub_task["source_type"]

    # Step 1: Identify specialist
    if source_type not in SOURCE_AGENT_MAP:
        raise ValueError(
            f"No research agent configured for source: {source_type}"
        )

    agent_name = SOURCE_AGENT_MAP[source_type]

    # Local retrieval needs no model delegation. Resolve only the selected reports.
    if source_type == "prior_report":
        reports = require_source("prior_report")
        if not reports:
            raise ValueError("No prior reports selected")
        ids = ["report_" + rid for rid in dict.fromkeys(reports)]
        for sid in ids:
            report = await asyncio.to_thread(read_source, sid)
            if report["status"] != "success":
                raise ValueError("Selected report is unavailable")
        return {"task_id": task_id, "agent": agent_name, "source_ids": ids}

    # Step 2: Build the common instruction
    scoped_instruction = (
        f"Assigned task ID: {task_id}\n"
        f"Required specialist: {agent_name}\n"
        f"Research query: {sub_task['query']}\n"
        f"Time horizon: {sub_task['time_horizon']}\n\n"       
        "Use the task tool to delegate this research "
        "to the required specialist. "
        "Do not execute the research yourself. "
        "Ensure the specialist persists its evidence in the "
        "appropriate scratch store. "
    # "After the specialist finishes, return only the persisted source IDs "
    # "as plain text, one ID per line. "
    # "Do not call another tool to format the response. "
    # "Do not call tools named JSON or response. "
    # "Do not invent source IDs or include raw research findings."
        # "After the specialist finishes, call ResearchEvidence with its persisted "
        # "source_ids. Do not invent references or include raw research findings."
        # Previous schema-based final answers made Groq invent formatting tools.
        "After the specialist finishes, briefly acknowledge completion. "
        "Evidence references are collected automatically from tool results. "
        "Do not invent references or include raw research findings."
    )

    # Step 3: Agent-specific input validation
    retrieval = source_type in ("uploaded_pdf", "web_search")
    if retrieval:
        scoped_instruction += (
            "\nDelegate once. Once relevant evidence is collected, stop and acknowledge completion. "
            "Do not repeat searches or delegate again for exhaustive coverage or to reformat IDs."
        )
    if source_type == "entity_extraction":

        source_ids = sub_task.get("source_ids", [])

        if not source_ids:
            raise ValueError(
                f"{task_id}: Entity extraction requires source_ids."
            )

        scoped_instruction += (
            "\nProcess only the supplied evidence in this invocation. After a successful read, "
            "save the graph even if no entities were found, using empty lists. Never save on a failed read."
            f"\nSource IDs: {', '.join(source_ids)}"
        )

   
    # Step 4: Execute the Research Executor normally.
    print(f"\nExecuting {task_id} using {agent_name}")

    # Async: use ainvoke instead of the original synchronous invoke.
    #result = insightforge_research_executor.invoke(
    # A new callback per invocation also isolates retries and concurrent tasks.
    collector = TaskEvidenceCollector(agent_name)
    limit = 30 if retrieval else max(20, 4 * len(sub_task.get("source_ids", [])) + 12)
    partial = False
    try:
        result = await insightforge_research_executor.ainvoke(
            {"messages": [HumanMessage(content=scoped_instruction)]},
            config={"recursion_limit": limit, "callbacks": [collector]},
        )
    except GraphRecursionError:
        # Only this attempt's specialist tool receipts can survive an interrupted graph.
        if (not retrieval or not collector.source_ids or not collector.delegations
                or any(name != agent_name for name in collector.delegations)):
            raise
        selected = require_source(source_type)
        if source_type == "uploaded_pdf" and selected == ():
            raise PermissionError("No documents selected")
        partial = True
        messages = []
        delegation_verified = True
    else:
        messages = result.get("messages", [])
        delegation_verified = any(
            call.get("name") == "task"
            and call.get("args", {}).get("subagent_type") == agent_name
            for message in messages
            for call in (getattr(message, "tool_calls", None) or [])
        )

    if not delegation_verified:
        raise RuntimeError(
            f"{task_id}: No valid DeepAgents delegation occurred."
        )

    # Previous: source_ids = extract_source_ids(str(messages[-1].content))
    # ToolStrategy puts validated output in state, not in final message text.
    # Previous: extract_source_ids(result["structured_response"]). The LLM
    # sometimes truncated IDs; successful tool receipts preserve their exact value.
    source_ids = list(collector.source_ids)

    if not source_ids:
        if source_type == "entity_extraction":
            reason = collector.save_error or ("invalid save receipt" if collector.save_attempts
                                              else "no graph save tool call")
            if any(getattr(m, "response_metadata", {}).get("finish_reason") == "length" for m in messages):
                reason = "truncated executor response"
            raise ValueError(f"{task_id}: {reason}")
        raise ValueError(
            f"{task_id}: No persisted evidence references were returned."
        )

    print(f"{task_id}: Delegation verified")

     # Previous validation was outside the loop, so only the LAST ID was checked:
    #    # Step 7: Validate source references against the scratch store.
    #     # for source_id in source_ids:
    #     #     if not source_exists(source_id):
    #     #         raise ValueError(
    #     #             f"{task_id}: Source {source_id} "
    #     #             "was not found in the scratch store."
    #     #         )
    # 
    #    # Step 7: Validate source references against the scratch store.
    #     for source_id in source_ids:
    #         source_result = read_source(source_id)
    # 
    #     print(
    #         f"Validating source: {source_id} | "
    #         f"Status: {source_result['status']}"
    #     )
    # 
    #     if source_result["status"] != "success":
    #         raise ValueError(
    #             f"{task_id}: Source {source_id} validation failed. "
    #             f"Status: {source_result['status']}. "
    #             f"Error: {source_result.get('message', 'No error details')}"
    #         )
    # 
    #     print(f"{source_id}: Source validated successfully")
    # Validate every reference, preserving storage failures for diagnosis.
    graph_inputs = set()
    validated = []
    for source_id in source_ids:
        if partial and not re.fullmatch(r"[0-9a-f]{16}" if source_type == "uploaded_pdf" else r"[0-9a-f]{32}", source_id):
            continue
        # Async: offload synchronous storage reads.
        #source_result = read_source(source_id)
        source_result = await asyncio.to_thread(
            read_source,source_id)
        print(f"Validating source: {source_id} | Status: {source_result['status']}")
        if partial:
            expected = "pdf_chunk" if source_type == "uploaded_pdf" else "web"
            if (source_result["status"] != "success" or source_result.get("source_type") != expected
                    or source_result.get("source_id") != source_id
                    or not isinstance(source_result.get("content"), str) or not source_result["content"].strip()):
                continue
        if source_result["status"] != "success":
            raise ValueError(
                f"{task_id}: Source {source_id} validation failed. "
                f"Status: {source_result['status']}. "
                f"Error: {source_result.get('message', 'No error details')}"
            )
        print(f"{source_id}: Source validated successfully")
        validated.append(source_id)
        if source_type == "entity_extraction":
            parent = source_result.get("metadata", {}).get("source_id")
            if source_result.get("source_type") != "entity_graph" or parent not in sub_task["source_ids"]:
                raise ValueError("Saved graph does not belong to the authorized source")
            graph_inputs.add(parent)
            if not source_result["content"].get("entities"):
                collector.warnings.append(f"{parent}: saved graph contains no extracted entities")

    if partial:
        if not validated:
            raise ValueError(f"{task_id}: Recursion limit reached without usable evidence.")
        collector.warnings.append("Recursion limit reached. Only validated evidence was retained.")
    # A saved graph is valid evidence, but it does not prove every input was used.
    # Preserve partial evidence and report coverage rather than claiming full extraction.
    if source_type == "entity_extraction":
        missing = [sid for sid in sub_task["source_ids"] if sid not in graph_inputs]
        if missing:
            collector.warnings.append(f"No saved graph for {len(missing)} input sources: {', '.join(missing)}")
    if collector.warnings:
        for warning in collector.warnings:
            print(f"{task_id}: Warning: {warning}")
    return {
        "task_id": task_id,
        "agent": agent_name,
        "delegation_verified": True,
        "source_ids": validated,
        **({"partial": True} if partial else {}),
        **({"warnings": collector.warnings} if collector.warnings else {}),
    }

def extract_source_ids(agent_response: str | dict) -> list[str]:
    """Read source IDs from plain text (or existing JSON responses)."""
    # Previous: always JSON-decode the final assistant message text.
    if isinstance(agent_response, dict):
        payload = agent_response
    else:
        try:
            payload = json.loads(agent_response)
        except (json.JSONDecodeError, TypeError):
            payload = None

    if isinstance(payload, dict):
        source_ids = payload.get("source_ids", [])
    else:
        source_ids = [
            line.strip().strip("` ").removeprefix("- ").strip()
            for line in agent_response.splitlines()
            if line.strip()
        ]

    if not isinstance(source_ids, list) or not source_ids:
        raise ValueError("Specialist returned no source_ids.")

    if not all(
        isinstance(source_id, str) and source_id.strip()
        for source_id in source_ids
    ):
        raise ValueError("Invalid source_ids.")

    return list(dict.fromkeys(source_ids))

# Previous sequential Researcher implementation (retained for reference):
# def researcher_node(state: ResearchState) -> dict:
#     print("\n=== EXECUTING RESEARCHER NODE ===")
# 
#     sub_tasks = state.get("sub_tasks", [])
# 
#     if not sub_tasks:
#         raise ValueError("Researcher received no subtasks.")
# 
#     research_results = []
#     all_source_ids = []
#     failed_tasks = []
# 
#     for sub_task in sub_tasks:
#         task_id = sub_task["id"]
#         source_type = sub_task["source_type"]
# 
#         print(f"\nStarting research task: {task_id}")
# 
#         try:
#             result = execute_research_task(sub_task)
# 
#             if not result.get("delegation_verified", False):
#                 raise RuntimeError(
#                     f"Delegation not verified for {task_id}"
#                 )
# 
#             if result.get("error"):
#                 raise RuntimeError(result["error"])
# 
#             # The executor must return source references.
#             # Do not pass raw agent messages to Synthesis.
#             source_ids = result.get("source_ids", [])
# 
#             if not isinstance(source_ids, list):
#                 raise ValueError(
#                     f"Invalid source_ids for {task_id}"
#                 )
# 
#             # Check the reference contract.
#             if any(
#                 not isinstance(source_id, str)
#                 or not source_id.strip()
#                 for source_id in source_ids
#             ):
#                 raise ValueError(
#                     f"Invalid source reference in {task_id}"
#                 )
# 
#             # No source references means this task is not
#             # yet ready for reference-based synthesis.
#             if not source_ids:
#                 raise ValueError(
#                     f"{task_id} returned no source references"
#                 )
# 
#             research_results.append({
#                 "task_id": task_id,
#                 "agent": result["agent"],
#                 "delegation_verified": True,
#                 "success": True,
#                 "source_ids": source_ids,
#             })
# 
#             all_source_ids.extend(source_ids)
# 
#             print(f"Completed research task: {task_id}")
# 
#         except Exception as e:
#             print(f"Research task {task_id} failed: {e}")
# 
#             failed_tasks.append(task_id)
# 
#             research_results.append({
#                 "task_id": task_id,
#                 "agent": SOURCE_AGENT_MAP.get(source_type),
#                 "delegation_verified": False,
#                 "success": False,
#                 "source_ids": [],
#                 "error": str(e),
#             })
# 
#     print("\n=== RESEARCH EXECUTION SUMMARY ===")
# 
#     for result in research_results:
#         print(
#             f"{result['task_id']} -> "
#             f"{result['agent']} -> "
#             f"{'COMPLETED' if result['success'] else 'FAILED'}"
#         )
# 
#     # Preserve source order while removing duplicates.
#     unique_source_ids = list(dict.fromkeys(all_source_ids))
# 
#     if len(failed_tasks) == len(sub_tasks):
#         status = "RESEARCH_FAILED"
#     elif failed_tasks:
#         status = "RESEARCH_PARTIAL"
#     else:
#         status = "RESEARCH_COMPLETED"
# 
#     return {
#         "status": status,
#         "research_results": research_results,
#         "source_ids": unique_source_ids,
#     }

# ==============================
# Async Researcher orchestration (new)
# ==============================
MAX_RESEARCH_RETRIES = 2


async def execute_with_retry(sub_task: dict) -> dict:
    """Retry only known Groq structured-output failures."""
    for attempt in range(MAX_RESEARCH_RETRIES + 1):
        try:
            # Previous: execute_research_task(sub_task)
            return await execute_research_task(sub_task)
        except BadRequestError as exc:
            body = exc.body or {}
            error = body.get("error", body) if isinstance(body, dict) else {}
            code = error.get("code") if isinstance(error, dict) else None
            if code not in {"tool_use_failed", "output_parse_failed"} or attempt == MAX_RESEARCH_RETRIES:
                raise
            delay = 2 ** attempt
            print(f"{sub_task['id']}: Groq {code}; retry {attempt + 1} in {delay}s")
            # Keep the provider's reason visible even when the retry succeeds.
            print(f"{sub_task['id']}: {error.get('message', 'Tool-call response rejected')}")
            # Async sleep lets other research tasks continue.
            await asyncio.sleep(delay)


async def extract_sources(sub_task):
    """Isolate each original and its tool receipts. Keep one task lifecycle in PostgreSQL."""
    ids = list(dict.fromkeys(sub_task.get("source_ids", [])))
    allowed = require_source(DERIVED_EVIDENCE)
    if not ids or allowed is None or not set(ids).issubset(allowed):
        raise PermissionError("Entity extraction needs authorized evidence from this run")
    limit = asyncio.Semaphore(2)

    async def extract(sid):
        async with limit:
            with source_scope(DERIVED_EVIDENCE, [sid]):
                return await execute_with_retry({**sub_task, "source_ids": [sid]})

    results = await asyncio.gather(*(extract(sid) for sid in ids), return_exceptions=True)
    graphs, warnings, failures = [], [], []
    for sid, result in zip(ids, results):
        if isinstance(result, asyncio.CancelledError):
            raise result
        if isinstance(result, Exception):
            reason = str(result) if isinstance(result, ValueError) else type(result).__name__
            if isinstance(result, BadRequestError) and isinstance(result.body, dict):
                detail = result.body.get("error", result.body)
                if isinstance(detail, dict):
                    reason = f"BadRequestError: {detail.get('code', 'unknown')}"
            failures.append({"source_id": sid, "reason": reason[:240]})
            continue
        graphs.extend(result["source_ids"])
        warnings.extend(result.get("warnings", []))
    return {"agent": SOURCE_AGENT_MAP["entity_extraction"], "delegation_verified": bool(graphs),
            "source_ids": list(dict.fromkeys(graphs)), "failed_sources": failures, "warnings": warnings}


async def run_research_task(sub_task: dict, run_id: str | None = None) -> dict:
    """Manage one specialist task and persist its lifecycle."""
    task_id = sub_task["id"]
    source_type = sub_task["source_type"]
    print(f"\nStarting research task: {task_id}")

    # New: persist running status without blocking the event loop.
    # Database failures propagate rather than masquerading as specialist failures.
    if run_id:
        await asyncio.to_thread(update_research_task_status, run_id=run_id,
                                task_id=task_id, status="in_progress")

    try:
        # Previous: result = execute_research_task(sub_task)
        if source_type == "entity_extraction":
            result = await extract_sources(sub_task)
        else:
            result = await execute_with_retry(sub_task)
        if source_type not in ("prior_report", "entity_extraction") and not result.get("delegation_verified", False):
            raise RuntimeError(f"Delegation not verified for {task_id}")
        if result.get("error"):
            raise RuntimeError(result["error"])

        # Preserve the original reference contract: no raw findings to Synthesis.
        source_ids = result.get("source_ids", [])
        if not isinstance(source_ids, list) or (not source_ids and not result.get("failed_sources")):
            raise ValueError(f"{task_id} returned no valid source references")
        if any(not isinstance(sid, str) or not sid.strip() for sid in source_ids):
            raise ValueError(f"Invalid source reference in {task_id}")
        task_result = {"task_id": task_id, "agent": result["agent"],
                       "delegation_verified": result.get("delegation_verified", False), "success": True,
                       "source_ids": source_ids}
        if result.get("warnings"):
            task_result["warnings"] = result["warnings"]
        if result.get("partial"):
            task_result["partial"] = True
        if result.get("failed_sources"):
            task_result["failed_sources"] = result["failed_sources"]
            print(f"{task_id}: {len(result['failed_sources'])} entity source failures")
            if not source_ids:
                task_result.update(success=False, error="Entity extraction failed for every source")
    except Exception as exc:
        print(f"Research task {task_id} failed: {exc}")
        task_result = {"task_id": task_id, "agent": SOURCE_AGENT_MAP.get(source_type),
                       "delegation_verified": False, "success": False,
                       "source_ids": [], "error": str(exc)}

    # PostgreSQL has no partial task status. Keep the partial flag in the task result JSON.
    if run_id:
        await asyncio.to_thread(update_research_task_status, run_id=run_id,
                                task_id=task_id,
                                status="completed" if task_result["success"] else "failed",
                                result=task_result)
    if task_result.get("partial"):
        print(f"Partial research task: {task_id}")
    elif task_result["success"]:
        print(f"Completed research task: {task_id}")
    return task_result


async def researcher_node(state: ResearchState) -> dict:
    print("\n=== EXECUTING RESEARCHER NODE ===")
    run_id = state.get("run_id")
    sub_tasks = state.get("sub_tasks", [])

    try:
        # New: enforce the per-run limit even when bypassing the Planner in tests.
        if not sub_tasks or len(sub_tasks) > MAX_RESEARCH_TASKS:
            raise ValueError(f"Researcher requires 1-{MAX_RESEARCH_TASKS} tasks")
        if len({task["id"] for task in sub_tasks}) != len(sub_tasks):
            raise ValueError("Duplicate research task IDs")
        # Reject the entire plan before even one concurrent task can start.
        validate_sources(state, sub_tasks)

        async def dispatch(task):
            if state.get("selected_sources") is None:
                return await run_research_task(task, run_id)
            kind = task["source_type"]
            ids = {"uploaded_pdf": state.get("document_ids", []),
                   "prior_report": state.get("prior_report_ids", [])}
            with source_scope(kind, ids.get(kind, [])):
                return await run_research_task(task, run_id)
        if run_id:
            await asyncio.to_thread(update_research_run_status, run_id=run_id,
                                    status="RESEARCHING")

        # New: separate tasks that require previously collected evidence.
        independent_tasks = [t for t in sub_tasks if t["source_type"] != "entity_extraction"]
        entity_tasks = [t for t in sub_tasks if t["source_type"] == "entity_extraction"]

        # Previous: for sub_task in sub_tasks: execute_research_task(sub_task)
        # New: gather schedules independent tasks concurrently, in input order.
        # No semaphore needed: the total number of tasks is already capped.
        print(f"Executing {len(independent_tasks)} independent research tasks concurrently.")
        results = await asyncio.gather(
            *(dispatch(task) for task in independent_tasks),
            return_exceptions=True,
        )
        # Wait for all siblings before propagating infrastructure errors.
        for result in results:
            if isinstance(result, BaseException):
                raise result
        research_results = list(results)

        # New: collect only successful evidence before entity extraction.
        evidence_ids = list(dict.fromkeys(
            sid for result in research_results if result["success"]
            for sid in result["source_ids"]
        ))
        print(f"Collected {len(evidence_ids)} unique evidence references.")
        for entity_task in entity_tasks:
            # If no evidence exists, existing executor validation marks this task failed.
            task = {**entity_task, "source_ids": evidence_ids.copy()}
            # Even automatic runs may derive graphs only from this run's successful receipts.
            with source_scope(DERIVED_EVIDENCE, evidence_ids):
                research_results.append(await run_research_task(task, run_id))

        # Restore Planner order, then preserve original deduplication behavior.
        task_order = {task["id"]: i for i, task in enumerate(sub_tasks)}
        research_results.sort(key=lambda result: task_order[result["task_id"]])
        unique_source_ids = list(dict.fromkeys(
            sid for result in research_results if result["success"]
            for sid in result["source_ids"]
        ))
        failed_tasks = [r["task_id"] for r in research_results if not r["success"]]
        if len(failed_tasks) == len(sub_tasks):
            status = "RESEARCH_FAILED"
        elif failed_tasks or any(r.get("partial") or r.get("failed_sources") for r in research_results):
            status = "RESEARCH_PARTIAL"
        else:
            status = "RESEARCH_COMPLETED"

        # New: persist overall run outcome.
        if run_id:
            await asyncio.to_thread(update_research_run_status, run_id=run_id, status=status)
        print("\n=== RESEARCH EXECUTION SUMMARY ===")
        for result in research_results:
            print(f"{result['task_id']} -> {result['agent']} -> "
                  f"{'PARTIAL' if result.get('partial') else 'COMPLETED' if result['success'] else 'FAILED'}")
        print(f"Total tasks: {len(sub_tasks)}")
        print(f"Failed tasks: {len(failed_tasks)}")
        print(f"Unique source IDs: {len(unique_source_ids)}")
        print(f"Research status: {status}")
        # Planner TODOs follow subtask order. Previously every TODO stayed pending.
        # Failed tasks remain pending (the TODO schema has no 'failed' status);
        # research_results and PostgreSQL carry their explicit failure details.
        todos = [{**todo, "status": "completed" if result["success"] and not result.get("partial") else "pending"}
                 for todo, result in zip(state.get("todos", []), research_results)]
        return {"status": status, "research_results": research_results,
                "source_ids": unique_source_ids, "todos": todos}
    except (Exception, asyncio.CancelledError) as exc:
        if run_id:
            try:
                # Cleanup is synchronous deliberately: cancellation must not leave
                # a detached database write when the event loop shuts down.
                fail_unfinished_research_run(run_id,
                    "Research run cancelled" if isinstance(exc, asyncio.CancelledError)
                    else f"Research run interrupted: {type(exc).__name__}: {exc}")
            except Exception as db_error:
                print(f"Could not update run status: {db_error}")
        raise


async def synthesis_node(state: ResearchState) -> dict:
    print("Executing Synthesis Node")

    # Previous placeholder: return {"status": "SYNTHESIZING"}.
    # New: use only this run's dynamically collected references.
    from synthesis_agent import synthesize_sources
    run_id = state.get("run_id")
    try:
        if run_id:
            await asyncio.to_thread(update_research_run_status, run_id, "SYNTHESIZING")
        result = await synthesize_sources(state.get("source_ids", []), state["research_brief"], run_id=run_id,
            research_tasks=state.get("sub_tasks", []), research_results=state.get("research_results", []),
            token_budget=int(os.getenv("SYNTHESIS_TOKEN_BUDGET", "6000")),
            credibility_threshold=float(os.getenv("SYNTHESIS_CREDIBILITY_THRESHOLD", "0.75")))
        # Preserve confirmed task failures for the Writer and its private replay, without raw errors.
        failed = [r["task_id"] for r in state.get("research_results", []) if r.get("success") is False]
        if failed:
            result["synthesis_metadata"]["failed_task_ids"] = failed
        partial = bool(failed) or state.get("status") == "RESEARCH_PARTIAL" or bool(result["synthesis_metadata"]["failed_sources"])
        status = "SYNTHESIS_PARTIAL" if partial else "SYNTHESIS_COMPLETED"
        if run_id:
            await asyncio.to_thread(update_research_run_status, run_id, status)
        return {**result, "status": status}
    except (Exception, asyncio.CancelledError):
        if run_id:
            update_research_run_status(run_id, "SYNTHESIS_FAILED")
        raise

MAX_WRITER_ATTEMPTS = 3

def build_writer_source_lookup(evidence_bundle):

    source_ids = set()

    for section in evidence_bundle.sections:
        for evidence in section.evidence:

            source_ids.add(evidence.primary_source_id)

            source_ids.update(
                evidence.supporting_source_ids
            )

            source_ids.update(
                evidence.conflicting_source_ids
            )

            for reference in evidence.source_evidence:
                source_ids.add(reference.source_id)

    source_lookup = {}

    for source_id in sorted(source_ids):

        source = read_source(source_id)

        if source.get("status") != "success":
            raise ValueError(
                f"Cannot resolve Writer source: {source_id}"
            )

        source_lookup[source_id] = {
            "source_type": source["source_type"],
            "metadata": source.get("metadata", {})
        }

    return source_lookup

MAX_WRITER_ATTEMPTS = 3


async def writer_node(state: ResearchState) -> dict:

    print("\n=== EXECUTING WRITER NODE ===")

    run_id = state.get("run_id")
    validation_feedback = ""

    try:

        if run_id:
            await asyncio.to_thread(
                update_research_run_status,
                run_id,
                "WRITING"
            )

        # Step 1: Reconstruct the validated evidence bundle
        evidence_bundle = EvidenceBundle.model_validate(
            state["evidence_bundle"]
        )
        if not any(section.evidence for section in evidence_bundle.sections):
            raise ValueError("No usable evidence is available for a grounded report.")

        # Step 2: Retrieve source metadata
        source_lookup = await asyncio.to_thread(
            build_writer_source_lookup,
            evidence_bundle
        )

        # Capture one private replay input, even if every Writer attempt fails.
        if run_id:
            try:
                await asyncio.to_thread(
                    save_writer_snapshot, run_id, state["research_brief"], state["sub_tasks"],
                    evidence_bundle, source_lookup, state["synthesis_metadata"]
                )
            except (OSError, ValueError, TypeError) as exc:
                print(f"Writer snapshot unavailable ({type(exc).__name__}); continuing research.")

        # Step 3: Initialize the LLM
        llm = ChatGroq(
            model=os.getenv(
                "GROQ_MODEL",
                "openai/gpt-oss-120b"
            ),
            temperature=0,
            max_tokens=16384
        )

        # Step 4: Generate and validate the report
        repair_state = {}
        for attempt in range(1, MAX_WRITER_ATTEMPTS + 1):

            print(
                f"Writer attempt {attempt}/"
                f"{MAX_WRITER_ATTEMPTS}"
            )

            try:

                writer_output = await asyncio.to_thread(
                    write_report,
                    llm=llm,
                    evidence_bundle=evidence_bundle,
                    research_brief=state["research_brief"],
                    research_tasks=state["sub_tasks"],
                    source_lookup=source_lookup,
                    validation_feedback=validation_feedback,
                    repair_state=repair_state,
                    synthesis_metadata=state["synthesis_metadata"]
                )

            except ValueError as exc:

                # Keep corrections from both retries without replaying entire rejected drafts.
                try:
                    errors = json.loads(str(exc))
                except json.JSONDecodeError:
                    errors = [str(exc)]
                if not isinstance(errors, list):
                    errors = [str(exc)]
                corrections = "\n".join(dict.fromkeys(str(error)[:500] for error in errors))
                validation_feedback += f"\nAttempt {attempt}:\n{corrections[:2000]}"

                print(f"Writer validation failed: {exc}")

                if attempt == MAX_WRITER_ATTEMPTS:
                    raise

                continue

            # Step 5: Persist successful execution status
            if run_id:
                await asyncio.to_thread(
                    update_research_run_status,
                    run_id,
                    "WRITER_COMPLETED"
                )

            print("Writer completed successfully")

            return {
                "status": "WRITER_COMPLETED",
                "writer_output": writer_output,
                "writer_attempts": attempt
            }

    except (Exception, asyncio.CancelledError):

        if run_id:
            try:
                update_research_run_status(
                    run_id,
                    "WRITER_FAILED"
                )
            except Exception as db_error:
                print(
                    f"Could not update Writer status: "
                    f"{db_error}"
                )

        raise


async def fact_checker_node(state: ResearchState) -> dict:

    print("\n=== EXECUTING FACT CHECKER NODE ===")

    run_id = state.get("run_id")

    try:

        if run_id:
            await asyncio.to_thread(
                update_research_run_status,
                run_id,
                "FACT_CHECKING"
            )

        # Execute existing Fact-Checker
        offline = state.get("selected_sources") is not None and "web_search" not in state["selected_sources"]
        with source_scope("stored_only" if offline else "verification", state.get("source_ids", [])):
            result = await asyncio.to_thread(
                fact_check_report, writer_output=state["writer_output"], sample_rate=0.20, min_claims=5
            )

        # Convert Pydantic result to dictionary
        fact_checker_output = result.model_dump(
            mode="json"
        )

        verification_summary = fact_checker_output[
            "verification_summary"
        ]
        if offline:
            note = "Verification used stored evidence only. No external web checks were performed."
            verification_summary["limitation"] = note
            fact_checker_output["markdown_report"] += "\n\n_" + note + "_"

        if run_id:
            await asyncio.to_thread(
                update_research_run_status,
                run_id,
                "FACT_CHECK_COMPLETED"
            )

        print("Fact-Checker completed")
        print(
            "Verification pass rate:",
            verification_summary["pass_rate"]
        )

        return {
            "status": "FACT_CHECK_COMPLETED",
            "fact_checker_output": fact_checker_output,
            "verification_summary": verification_summary,
            "report": fact_checker_output["markdown_report"]
        }

    except (Exception, asyncio.CancelledError):

        if run_id:
            try:
                update_research_run_status(
                    run_id,
                    "FACT_CHECK_FAILED"
                )
            except Exception as db_error:
                print(
                    f"Could not update status: {db_error}"
                )

        raise


def clarification_node(state: ResearchState) -> dict:
    print("Executing Clarification Node")

    return {"status": "CLARIFICATION_REQUIRED"}


async def complete_node(state: ResearchState) -> dict:

    print("\n=== EXECUTING COMPLETE NODE ===")

    run_id = state["run_id"]

    try:

        report_dir = (
            Path(__file__).resolve().parent
            / "data"
            / "reports"
        )

        report_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        report_path = report_dir / f"{run_id}.json"

        report_data = {
            "run_id": run_id,
            "research_brief": state["research_brief"],
            "research_tasks": state["sub_tasks"],
            "research_results": state["research_results"],
            "source_ids": state["source_ids"],
            "synthesis_metadata": state["synthesis_metadata"],
            "writer_output": state["writer_output"],
            "fact_checker_output": state["fact_checker_output"],
            "verification_summary": state["verification_summary"],
            "markdown_report": state["report"]
        }

        # Write to temporary file first
        temp_path = report_path.with_suffix(".tmp")

        await asyncio.to_thread(
            temp_path.write_text,
            json.dumps(
                report_data,
                indent=2,
                ensure_ascii=False,
                default=str
            ),
            encoding="utf-8"
        )

        # Publish the completed report
        temp_path.replace(report_path)

        await asyncio.to_thread(
            update_research_run_status,
            run_id,
            "COMPLETE"
        )

        print(f"Report saved: {report_path}")

        return {
            "status": "COMPLETE",
            "report_path": str(report_path)
        }

    except (Exception, asyncio.CancelledError):

        try:
            update_research_run_status(
                run_id,
                "FAILED"
            )
        except Exception as db_error:
            print(f"Could not update status: {db_error}")

        raise

def route_after_planner(state: ResearchState) -> str:

    if state["needs_clarification"]:
        return "clarification"

    return "researcher"

# ==============================
# Build LangGraph Workflow
# ==============================

builder = StateGraph(ResearchState)

builder.add_node("initialize_run",initialize_run_node)
builder.add_node("input_guardrail", input_guardrail_node)
builder.add_node("output_guardrail", output_guardrail_node)
builder.add_node("planner", planner_node)
builder.add_node("researcher", researcher_node)
builder.add_node("synthesis", synthesis_node)
builder.add_node("writer", writer_node)
builder.add_node("fact_checker", fact_checker_node)
builder.add_node("clarification", clarification_node)
builder.add_node("complete", complete_node)

builder.add_edge(START, "initialize_run")
builder.add_edge("initialize_run", "input_guardrail")
builder.add_conditional_edges("input_guardrail",
    lambda state: "planner" if state["status"] == "PLANNING" else END, ["planner", END])

builder.add_conditional_edges(
    "planner",
    route_after_planner,
    {
        "clarification": "clarification",
        "researcher": "researcher"
    }
)

builder.add_edge("clarification", END)
# Previous: builder.add_edge("researcher", END).
# New: no Synthesis on a wholly failed run, and no Writer/Fact Checker execution.
builder.add_conditional_edges("researcher", lambda state: "synthesis" if state.get("source_ids") and state["status"] in {"RESEARCH_COMPLETED", "RESEARCH_PARTIAL"} else END,
                              {"synthesis": "synthesis", END: END})
builder.add_edge("synthesis", "writer")
builder.add_edge("writer", "fact_checker")
builder.add_edge("fact_checker", "output_guardrail")
builder.add_conditional_edges("output_guardrail",
    lambda state: "complete" if state["status"] == "FACT_CHECK_COMPLETED" else END, ["complete", END])
builder.add_edge("complete", END)
workflow = builder.compile()





# Previous synchronous standalone test (retained for reference):
# if __name__ == "__main__":
# 
#     from pprint import pprint
#     from entity_store import close_qdrant_client
# 
#     test_state = {
#         "research_brief": (
#             "Research international student retention "
#             "in Australian universities."
#         ),
#         "sub_tasks": [
#             {
#                 "id": "T1",
#                 "query": (
#                     "Analyse international student withdrawal "
#                     "rates in the university database for 2025."
#                 ),
#                 "source_type": "database",
#                 "time_horizon": "2025",
#                 "priority": 1,
#             },
#             {
#                 "id": "T2",
#                 "query": (
#                     "Research Australian international student "
#                     "retention and withdrawal trends."
#                 ),
#                 "source_type": "web_search",
#                 "time_horizon": "2021-2026",
#                 "priority": 2,
#             },
#             {
#                 "id": "T3",
#                 "query": (
#                     "Find evidence about student retention "
#                     "and withdrawals in uploaded PDFs."
#                 ),
#                 "source_type": "uploaded_pdf",
#                 "time_horizon": "2021-2026",
#                 "priority": 3,
#             },
#         ],
#     }
# 
#     try:
#         result = researcher_node(test_state)
# 
#         print("\n=== RESEARCHER NODE OUTPUT ===")
#         pprint({
#             "status": result["status"],
#             "task_count": len(result["research_results"]),
#             "task_summary": [
#                 {
#                     "task_id": r["task_id"],
#                     "agent": r["agent"],
#                     "success": (
#                         r.get("delegation_verified", False)
#                         and "error" not in r
#                     ),
#                 }
#                 for r in result["research_results"]
#             ],
#         })
# 
#     finally:
#         close_qdrant_client()

# New asynchronous four-specialist integration test.
async def main():

    from pprint import pprint
    from entity_store import close_qdrant_client
    import signal
    # SIGTERM previously killed the process before Researcher's cancellation
    # cleanup. Route a normal termination request through asyncio cancellation.
    main_task = asyncio.current_task()
    previous_sigterm = signal.signal(signal.SIGTERM, lambda *_: main_task.cancel())

    test_state = {
        "research_brief": (
            "Research international student retention "
            "in Australian universities."
        ),
        "sub_tasks": [
            {
                "id": "T1",
                "query": (
                    "Analyse international student withdrawal "
                    "rates in the university database for 2025."
                ),
                "source_type": "database",
                "time_horizon": "2025",
                "priority": 1,
            },
            {
                "id": "T2",
                "query": (
                    "Research Australian international student "
                    "retention and withdrawal trends."
                ),
                "source_type": "web_search",
                "time_horizon": "2021-2026",
                "priority": 2,
            },
            {
                "id": "T3",
                "query": (
                    "Find evidence about student retention "
                    "and withdrawals in uploaded PDFs."
                ),
                "source_type": "uploaded_pdf",
                "time_horizon": "2021-2026",
                "priority": 3,
            },
            # New: dependent fourth specialist; IDs supplied by Researcher.
            {
                "id": "T4",
                "query": "Extract entities, relationships and claims about student retention from collected evidence.",
                "source_type": "entity_extraction",
                "time_horizon": "2021-2026",
                "priority": 4,
            },
        ],
    }

    try:
        # New: persist the test run and tasks before invoking Researcher.
        run_id = await asyncio.to_thread(create_research_run, test_state["research_brief"])
        test_state["run_id"] = run_id
        await asyncio.to_thread(save_research_tasks, run_id=run_id, sub_tasks=test_state["sub_tasks"])
        print(f"Test Run ID: {run_id}")
        # Previous: result = researcher_node(test_state)
        result = await researcher_node(test_state)

        print("\n=== RESEARCHER NODE OUTPUT ===")
        pprint({
            "run_id": run_id,
            "status": result["status"],
            "source_count": len(result["source_ids"]),
            "task_count": len(result["research_results"]),
            "task_summary": [
                {
                    "task_id": r["task_id"],
                    "agent": r["agent"],
                    "error": r.get("error"),
                    "source_count": len(r["source_ids"]),
                    "success": (
                        r.get("delegation_verified", False)
                        and "error" not in r
                    ),
                }
                for r in result["research_results"]
            ],
        })

    finally:
        close_qdrant_client()
        signal.signal(signal.SIGTERM, previous_sigterm)


if __name__ == "__main__":
    asyncio.run(main())
