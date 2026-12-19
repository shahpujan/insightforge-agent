
from typing import List
from langchain_core.tools import BaseTool


DOCUMENT_READER_TOOL_NAMES = {
    "search_documents",
}

WEB_SEARCH_TOOL_NAMES = {
    "search_web",
    "fetch_article",
    #"save_web_source",
}

ENTITY_EXTRACTOR_TOOL_NAMES = {
    "read_source",
    #"extract_entities",
    "save_entity_graph",
    #"search_entities",
}


def get_document_reader_tools(
    tools: List[BaseTool],
) -> List[BaseTool]:
    return [
        tool for tool in tools
        if tool.name in DOCUMENT_READER_TOOL_NAMES
    ]


def get_web_search_tools(
    tools: List[BaseTool],
) -> List[BaseTool]:
    return [
        tool for tool in tools
        if tool.name in WEB_SEARCH_TOOL_NAMES
    ]


def get_entity_extractor_tools(
    tools: List[BaseTool],
) -> List[BaseTool]:
    return [
        tool for tool in tools
        if tool.name in ENTITY_EXTRACTOR_TOOL_NAMES
    ]