
"""Tests for InsightForge research subagents."""

import json
from pathlib import Path

from agent import create_research_agents
from document_tools import search_documents
from web_tools import search_web, fetch_article
from entity_tools import read_source, save_entity_graph


BASE_DIR = Path(__file__).resolve().parent
WEB_EVIDENCE_DIR = BASE_DIR / "data" / "web_evidence"
ENTITY_DIR = BASE_DIR / "data" / "entities"


def get_agents():
    """Create the three research agents using the existing factory."""

    all_tools = [
        search_documents,
        search_web,
        fetch_article,
        read_source,
        save_entity_graph,
    ]

    return create_research_agents(all_tools)


# =====================================================
# TEST 1: DOCUMENT READER AGENT
# =====================================================

def test_document_agent():
    """Test document retrieval using the Document Reader Agent."""

    agents = get_agents()
    document_agent = agents["document_reader_agent"]

    question = (
        "Find evidence about factors affecting "
        "student retention in university reports."
    )

    print(f"\nResearch Question: {question}")

    result = document_agent.invoke({
        "messages": [
            {
                "role": "user",
                "content": question,
            }
        ]
    })

    print("\n========== DOCUMENT AGENT EXECUTION ==========")

    tool_called = False
    tool_succeeded = False

    for message in result["messages"]:

        if message.type == "ai":
            for tool_call in getattr(message, "tool_calls", []):
                print(f"\nTool: {tool_call['name']}")
                print(f"Arguments: {tool_call['args']}")

                if tool_call["name"] == "search_documents":
                    tool_called = True

        elif message.type == "tool":
            print(f"\nTool Response: {str(message.content)[:1000]}")

            if message.name == "search_documents":
                tool_succeeded = message.status != "error"

    print("\n========== FINAL RESPONSE ==========")
    print(result["messages"][-1].content)

    assert tool_called, "Agent did not invoke search_documents."
    assert tool_succeeded, "search_documents did not complete successfully."

    print("\nSUCCESS: Document Reader Agent test passed!")


# =====================================================
# TEST 2: WEB SEARCH AGENT
# =====================================================
def test_web_search_agent():
    """Test web searching and evidence collection."""

    agents = get_agents()
    web_agent = agents["web_search_agent"]

    print("\n========== TESTING WEB SEARCH AGENT ==========")

    question = (
        "Research factors affecting student retention "
        "in Australian universities. Find up to 3 credible "
        "sources, retrieve their content and save the evidence."
    )

    web_result = web_agent.invoke({
        "messages": [
            {
                "role": "user",
                "content": question,
            }
        ]
    })

    web_tool_names = []
    successful_fetch = False

    for message in web_result["messages"]:

        if message.type == "ai":
            for call in getattr(message, "tool_calls", []):
                web_tool_names.append(call["name"])

                print(f"\nTool called: {call['name']}")
                print(f"Arguments: {str(call['args'])[:300]}")

        elif message.type == "tool":
            print(f"\nTool response ({message.name}):")
            print(str(message.content)[:500])

            if (
                message.name == "fetch_article"
                and message.status != "error"
            ):
                successful_fetch = True

    print("\n========== WEB SEARCH AGENT RESPONSE ==========")
    print(web_result["messages"][-1].content)

    assert "search_web" in web_tool_names, (
        "Web Search Agent did not invoke search_web."
    )

    assert "fetch_article" in web_tool_names, (
        "Web Search Agent did not invoke fetch_article."
    )

    assert successful_fetch, (
        "fetch_article did not complete successfully."
    )

    print("\nSUCCESS: Web Search Agent test passed!")


# =====================================================
# TEST 3: ENTITY EXTRACTOR AGENT
# =====================================================

def test_entity_extractor_agent():
    """Test entity extraction using previously saved web evidence."""

    print("\n========== TESTING ENTITY EXTRACTOR AGENT ==========")

    source_files = sorted(WEB_EVIDENCE_DIR.glob("*.json"))

    assert source_files, (
        "No saved web evidence found in data/web_evidence."
    )

    # Reuse an existing source instead of running Web Search.
    source_id = source_files[0].stem

    print(f"\nUsing existing source_id: {source_id}")

    agents = get_agents()
    entity_agent = agents["entity_extractor_agent"]

    result = entity_agent.invoke({
        "messages": [
            {
                "role": "user",
                "content": (
                    f"Read the existing source_id {source_id}. "
                    "Extract important entities and relationships "
                    "supported by this source. "
                    "Save the entity graph and return its graph_id. "
                    "Do not perform any web searches."
                ),
            }
        ]
    })

    tool_names = []
    saved_graph_id = None

    print("\n========== ENTITY AGENT EXECUTION ==========")

    for message in result["messages"]:

        if message.type == "ai":
            for call in getattr(message, "tool_calls", []):
                tool_names.append(call["name"])

                print(f"\nTool called: {call['name']}")
                print(f"Arguments: {str(call['args'])[:300]}")

        elif message.type == "tool":
            print(f"\nTool response ({message.name}):")
            print(str(message.content)[:500])

            if message.name == "save_entity_graph":
                try:
                    tool_result = json.loads(message.content)
                except json.JSONDecodeError:
                    continue

                if tool_result.get("status") == "saved":
                    saved_graph_id = tool_result["graph_id"]

    assert "read_source" in tool_names, (
        "Entity Extractor did not invoke read_source."
    )

    assert "save_entity_graph" in tool_names, (
        "Entity Extractor did not invoke save_entity_graph."
    )

    assert saved_graph_id is not None, (
        "Entity graph was not successfully saved."
    )

    # Verify that the JSON graph was actually created.
    graph_file = ENTITY_DIR / f"{saved_graph_id}.json"

    assert graph_file.exists(), (
        f"Saved entity graph file not found: {graph_file}"
    )

    with graph_file.open("r", encoding="utf-8") as file:
        graph = json.load(file)

    assert graph["source_id"] == source_id
    assert isinstance(graph["entities"], list)
    assert isinstance(graph["relationships"], list)

    print("\n========== ENTITY EXTRACTION RESULTS ==========")
    print("Graph ID:", saved_graph_id)
    print("Entities:", len(graph["entities"]))
    print("Relationships:", len(graph["relationships"]))

    print("\n========== FINAL RESPONSE ==========")
    print(result["messages"][-1].content)

    print("\nSUCCESS: Entity Extractor Agent test passed!")
