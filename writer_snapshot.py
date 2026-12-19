"""Private Writer inputs and replay artifacts, separate from published reports."""
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID

from synthesis_schema import EvidenceBundle


ROOT = Path(__file__).resolve().parent / "data" / "writer_runs"
_SECRET = re.compile(
    r"password|passwd|secret|credential|authorization|api[_-]?key|access[_-]?token|"
    r"refresh[_-]?token|webhook|cookie|connection_string|database_url|"
    r"^(?:token|env|environment|environment_variables|headers|config)$", re.I
)


def _private_data(value):
    # Never serialize application state, clients or environment configuration.
    if isinstance(value, dict):
        return {k: _private_data(v) for k, v in value.items() if not _SECRET.search(k)}
    if isinstance(value, (list, tuple)):
        return [_private_data(v) for v in value]
    if isinstance(value, str):
        value = re.sub(r"https?://hooks\.slack\.com/\S+|\b[\w+.-]+://[^\s/]+:[^\s/]+@\S+",
                       "[redacted]", value, flags=re.I)
        value = re.sub(r"(?i)\b(?:bearer\s+|gsk_|sk-)[\w.-]+", "[redacted]", value)
        return re.sub(r"(?i)(api[_-]?key|password|token|secret|signature)\s*[:=]\s*([^\s&]+)",
                      r"\1=[redacted]", value)
    return value


def run_directory(run_id):
    directory = ROOT / str(UUID(str(run_id)))
    if ROOT.is_symlink() or directory.is_symlink():
        raise ValueError("Invalid Writer snapshot directory")
    return directory


def _write(path, content):
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.parent.mkdir(mode=0o700, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as temp:
            temp.write(content)
            temp.flush()
            os.fsync(temp.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def save_writer_snapshot(run_id, research_brief, research_tasks, evidence_bundle,
                         source_lookup, synthesis_metadata):
    directory = run_directory(run_id)
    snapshot = {
        "run_id": directory.name,
        "snapshot_timestamp": datetime.now(timezone.utc).isoformat(),
        "research_brief": research_brief,
        "research_tasks": research_tasks,
        "evidence_bundle": evidence_bundle.model_dump(mode="json"),
        "source_lookup": {key: {"source_type": source["source_type"],
                                "metadata": source.get("metadata", {})}
                          for key, source in source_lookup.items()},
        "synthesis_metadata": synthesis_metadata,
    }
    _write(directory / "writer_input.json",
           json.dumps(_private_data(snapshot), ensure_ascii=False))


def load_writer_snapshot(run_id):
    directory = run_directory(run_id)
    path = directory / "writer_input.json"
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"No private Writer snapshot for {directory.name}")
    snapshot = json.loads(path.read_text(encoding="utf-8"))
    if snapshot["run_id"] != directory.name:
        raise ValueError("Writer snapshot run ID mismatch")
    bundle = EvidenceBundle.model_validate(snapshot["evidence_bundle"])
    for section in bundle.sections:
        for item in section.evidence:
            refs = [item.primary_source_id, *item.supporting_source_ids,
                    *item.conflicting_source_ids, *(ref.source_id for ref in item.source_evidence)]
            if any(key not in snapshot["source_lookup"] for key in refs):
                raise ValueError("Incomplete snapshot source references")
    return dict(research_brief=snapshot["research_brief"], research_tasks=snapshot["research_tasks"],
                evidence_bundle=bundle, source_lookup=snapshot["source_lookup"],
                synthesis_metadata=snapshot["synthesis_metadata"])


def save_replay_report(run_id, markdown):
    path = run_directory(run_id) / "writer_replay.md"
    _write(path, _private_data(markdown))
    return path
