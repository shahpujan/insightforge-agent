"""Offline regression tests. No project database, external models or evidence stores."""
import asyncio
import json
import os
import runpy
import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest

import writer_snapshot as store
from synthesis_schema import EvidenceBundle


@pytest.fixture
def snapshot(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "ROOT", tmp_path / "writer_runs")
    monkeypatch.setenv("GROQ_API_KEY", "private-test-credential")
    run_id = str(uuid4())
    bundle = EvidenceBundle.model_validate({"sections": [{
        "theme": "Retention", "confidence": "HIGH", "evidence": [{
            "entity": "University", "claim": "Retention improved.", "confidence": "HIGH",
            "primary_source_id": "primary", "supporting_source_ids": ["support"],
            "evidence_excerpt": "Retention improved."
        }]
    }]})
    inputs = dict(
        research_brief="Compare retention", research_tasks=[{"id": "T1", "query": "Retention"}],
        evidence_bundle=bundle, synthesis_metadata={"token_budget": {"omitted": []}},
        source_lookup={"primary": {"source_type": "web", "metadata": {"title": "Headline"}},
                       "support": {"source_type": "database", "metadata": {"row_count": 1}}},
    )
    store.save_writer_snapshot(run_id, **inputs)
    return run_id, inputs, store.run_directory(run_id) / "writer_input.json"


def test_private_roundtrip(snapshot):
    run_id, inputs, path = snapshot
    assert store.load_writer_snapshot(run_id) == inputs
    assert datetime.fromisoformat(json.loads(path.read_text())["snapshot_timestamp"]).utcoffset() is not None
    if os.name == "posix":
        assert path.stat().st_mode & 0o077 == 0
        assert path.parent.stat().st_mode & 0o077 == 0


def test_secret_and_body_exclusion(snapshot):
    run_id, inputs, path = snapshot
    source = inputs["source_lookup"]["primary"]
    source["content"] = "private-test-content"
    source["metadata"].update(api_key="private-test-key", headers={"Authorization": "private-test-auth"},
                              url="https://example.org/?token=private-test-token")
    store.save_writer_snapshot(run_id, **inputs)
    assert "private-test" not in path.read_text()
    assert "api_key" in source["metadata"]


def test_atomic_failure_preserves_previous_file(snapshot, monkeypatch):
    run_id, inputs, path = snapshot
    old = path.read_bytes()
    monkeypatch.setattr(Path, "replace", Mock(side_effect=OSError("interrupted")))
    with pytest.raises(OSError):
        store.save_writer_snapshot(run_id, **inputs)
    assert path.read_bytes() == old
    assert list(path.parent.iterdir()) == [path]


def test_rejects_wrong_run_and_missing_references(snapshot):
    run_id, _, path = snapshot
    with pytest.raises(ValueError):
        store.load_writer_snapshot("../reports")
    with pytest.raises(ValueError, match="No private"):
        store.load_writer_snapshot(str(uuid4()))
    data = json.loads(path.read_text())
    del data["source_lookup"]["support"]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="references"):
        store.load_writer_snapshot(run_id)
    data["run_id"] = str(uuid4())
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="mismatch"):
        store.load_writer_snapshot(run_id)


@pytest.fixture
def replay(monkeypatch):
    import langchain_groq
    import writer_agent
    import dotenv

    monkeypatch.setattr(dotenv, "load_dotenv", Mock())
    model = Mock()
    writer = Mock()
    monkeypatch.setattr(langchain_groq, "ChatGroq", model)
    monkeypatch.setattr(writer_agent, "write_report", writer)
    script = runpy.run_path(str(Path(__file__).with_name("test_writer_agent.py")))
    return script["replay_writer"], model, writer


def test_check_only(snapshot, replay):
    run_id, _, _ = snapshot
    run, model, writer = replay
    run(run_id, check_only=True)
    model.assert_not_called()
    writer.assert_not_called()


def test_replay_retries_and_saves_only_private_markdown(snapshot, replay, monkeypatch, capsys):
    run_id, inputs, path = snapshot
    run, _, writer = replay

    @contextmanager
    def usage():
        yield SimpleNamespace(usage_metadata={"model": {"input_tokens": 90, "output_tokens": 12}})

    monkeypatch.setattr("langchain_core.callbacks.get_usage_metadata_callback", usage)
    writer.side_effect = [ValueError("wrong count"), ValueError("wrong cohort"),
                          {"markdown_report": "# Findings"}]
    run(run_id)
    assert writer.call_count == 3
    for key, value in inputs.items():
        assert writer.call_args.kwargs[key] == value
    feedback = writer.call_args.kwargs["validation_feedback"]
    assert "wrong count" in feedback and "wrong cohort" in feedback
    log = capsys.readouterr().out
    assert log.count("input_tokens") == log.count("output_tokens") == 3
    assert "90" in log and "12" in log and "Total elapsed" in log
    assert log.count("failed validation") == 2
    assert path.with_name("writer_replay.md").read_text() == "# Findings"
    assert store.load_writer_snapshot(run_id) == inputs


def test_exhaustion_does_not_publish(snapshot, replay, capsys):
    run_id, _, path = snapshot
    run, _, writer = replay
    writer.side_effect = ValueError("unsupported")
    with pytest.raises(ValueError, match="3 attempts"):
        run(run_id)
    assert writer.call_count == 3
    assert "Total elapsed" in capsys.readouterr().out
    assert not path.with_name("writer_replay.md").exists()


def test_writer_node_snapshots_once_before_first_attempt(snapshot, monkeypatch):
    _, inputs, _ = snapshot
    run_id = str(uuid4())
    path = store.run_directory(run_id) / "writer_input.json"
    assert not path.exists()
    for module in ("source_resolver", "deep_agent", "writer_agent", "fact_checker_agent",
                   "research_store", "langchain_groq"):
        monkeypatch.setitem(sys.modules, module, Mock(ResearchSubTask=dict))
    save = Mock(wraps=store.save_writer_snapshot)
    monkeypatch.setattr(store, "save_writer_snapshot", save)
    workflow = runpy.run_path(str(Path(__file__).resolve().parents[1] / "workflow.py"))
    node = workflow["writer_node"]
    monkeypatch.setitem(node.__globals__, "build_writer_source_lookup",
                        Mock(return_value=inputs["source_lookup"]))

    def reject(**kwargs):
        assert store.load_writer_snapshot(run_id) == inputs
        raise ValueError("offline rejection")

    writer = Mock(side_effect=reject)
    monkeypatch.setitem(node.__globals__, "write_report", writer)
    state = dict(run_id=run_id, research_brief=inputs["research_brief"],
                 sub_tasks=inputs["research_tasks"], synthesis_metadata=inputs["synthesis_metadata"],
                 evidence_bundle=inputs["evidence_bundle"].model_dump(mode="json"))
    with pytest.raises(ValueError, match="offline rejection"):
        asyncio.run(node(state))
    save.assert_called_once()
    assert writer.call_count == 3
    assert store.load_writer_snapshot(run_id) == inputs
