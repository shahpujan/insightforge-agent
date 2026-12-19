"""Source restrictions for one concurrent research task at a time."""

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Literal

SourceType = Literal["web_search", "uploaded_pdf", "prior_report", "database"]

# Internal processing permission, never a user-selectable research source.
DERIVED_EVIDENCE = "derived_evidence"

# Context follows async tasks and LangChain worker threads, unlike a global allowlist.
# None preserves existing standalone tools and scheduled runs without preferences.
_scope = ContextVar("research_source", default=None)


@contextmanager
def source_scope(source, ids=()):
    token = _scope.set((source, tuple(ids)))
    try:
        yield
    finally:
        _scope.reset(token)


def require_source(source, evidence_id=None):
    """Check before any tool I/O. IDs come from the workflow, never the model."""
    scope = _scope.get()
    if scope is None:
        return None
    allowed, ids = scope
    if source != allowed or (evidence_id is not None and evidence_id not in ids):
        raise PermissionError("Source is outside the selected research scope")
    return ids


def stored_only():
    scope = _scope.get()
    return scope is not None and scope[0] == "stored_only"


def validate_sources(state, tasks):
    selected = state.get("selected_sources")
    if selected is None:
        if any(t["source_type"] == "prior_report" for t in tasks):
            raise ValueError("Prior reports require an explicit selection")
        return
    requested = {task["source_type"] for task in tasks} - {"entity_extraction"}
    if not requested or not requested.issubset(selected):
        raise ValueError("Plan requires unavailable research sources")
    if "uploaded_pdf" in requested and not state.get("document_ids"):
        raise ValueError("Select uploaded documents")
    if "prior_report" in requested and not state.get("prior_report_ids"):
        raise ValueError("Select prior reports")
