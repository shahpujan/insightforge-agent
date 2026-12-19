import json
from datetime import date
from time import perf_counter

from langchain_core.messages import HumanMessage


def run_planner(brief):
    # Only load the live Planner when this manual check is invoked.
    from deep_agent import insightforge_planner
    from workflow import validate_task_graph

    print("\n" + "=" * 60)
    print("Research brief:", brief)

    start = perf_counter()

    result = insightforge_planner.invoke({
        "messages": [
            HumanMessage(
                content=(
                    "MODE: PLANNING\n"
                    f"Current date: {date.today().isoformat()}\n"
                    f"Research brief: {brief}\n"
                    "Assess whether clarification is required. "
                    "If clarification is required, return it using "
                    "the ResearchTaskGraph structured output tool. "
                    "Otherwise, generate a typed research task graph "
                    "and initialise TODO statuses as pending. "
                    "Always use the ResearchTaskGraph structured output tool. "
                    "Do not respond in natural language. "
                    "Do not execute any research tasks."
                )
            )
        ]
    })

    elapsed = perf_counter() - start

    task_graph = result.get("structured_response")
    todos = result.get("todos", [])

    if task_graph is None:
        raise ValueError("Planner did not return a task graph.")

    print(json.dumps(task_graph, indent=2, default=str))

    if task_graph["needs_clarification"]:
        print("Clarification:", task_graph["clarification_question"])
        return

    sub_tasks = task_graph["sub_tasks"]
    print("Number of tasks:", len(sub_tasks))
    print("Number of TODOs:", len(todos))
    print("TODOs:", json.dumps(todos, indent=2, default=str))

    validate_task_graph(sub_tasks, todos)

    print("\nSelected sources:")

    for task in sub_tasks:
        print(task["id"], "->", task["source_type"])

    print("\nExecution time:", round(elapsed, 2), "seconds")


if __name__ == "__main__":

    run_planner(
        "Compare BYD and Tesla's electric vehicle "
        "market strategies in Europe during 2025."
    )
