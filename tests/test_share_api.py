"""Offline sharing routes using real JWTs, temporary reports and mocked run status."""
import json
import secrets
import sys
from unittest.mock import Mock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import SQLAlchemyError

import share_service

with pytest.MonkeyPatch.context() as modules:
    for name in ("workflow", "source_resolver", "research_store", "pdf_export"):
        modules.setitem(sys.modules, name, Mock())
    modules.delitem(sys.modules, "api", raising=False)
    import api
    sys.modules.pop("api")


MARKDOWN = "# Findings\n**Confidence: HIGH**\nDemand increased [Source: example.org] [UNVERIFIED]"


@pytest.fixture
def report(tmp_path, monkeypatch):
    monkeypatch.setenv("JWT_SECRET_KEY", secrets.token_urlsafe(32))
    monkeypatch.setattr(api, "REPORT_DIR", tmp_path)
    monkeypatch.setattr(api, "get_research_status", Mock(return_value={"status": "COMPLETE"}))
    rid = str(uuid4())
    path = tmp_path / f"{rid}.json"
    path.write_text(json.dumps({
        "run_id": rid, "research_brief": "Demand", "markdown_report": MARKDOWN,
        "writer_output": {"markdown_report": "Unverified draft", "evidence_lookup": {"private": 1}},
        "research_results": [{"query": "SELECT * FROM private_table"}],
        "synthesis_metadata": {"history": "private"}, "source_ids": ["private"],
    }))
    with TestClient(api.app) as client:
        yield client, path


def bearer(token):
    return {"Authorization": f"Bearer {token}"}


def test_sharing_is_report_specific(report, caplog):
    client, path = report
    issued = client.post(f"/reports/{path.stem}/share")
    assert issued.status_code == 200 and issued.headers["cache-control"] == "no-store"
    token = issued.json()["token"]
    assert issued.json()["expires_in"] == 604800
    assert share_service.validate_share_token(token) == path.stem
    other = str(uuid4())
    response = client.get("/shared/reports", headers=bearer(token),
                          params={"report_id": other, "run_id": other})
    assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
    assert response.json() == {"report_id": path.stem, "research_brief": "Demand",
                               "markdown_report": MARKDOWN}
    assert all(call.args == (path.stem,) for call in api.get_research_status.call_args_list)
    assert token not in caplog.text
    assert "writer_output" in client.get(f"/reports/{path.stem}").json()


def test_bad_uuid(report):
    client, _ = report
    response = client.post("/reports/not-a-uuid/share")
    assert response.status_code == 422
    assert response.headers["cache-control"] == "no-store"
    api.get_research_status.assert_not_called()


def test_invalid_credentials_never_load_reports(report, monkeypatch, caplog):
    client, path = report
    token = share_service.generate_share_token(path.stem)
    monkeypatch.setattr(share_service, "time", lambda: 1)
    expired = share_service.generate_share_token(path.stem)
    for headers in ({}, {"Authorization": "Basic invalid"}, bearer("bad"),
                    bearer(token + "x"), bearer(expired)):
        response = client.get("/shared/reports", headers=headers)
        assert response.status_code == 401
        assert response.headers["www-authenticate"] == "Bearer"
        assert response.headers["cache-control"] == "no-store"
        assert token not in response.text and expired not in response.text
    assert token not in caplog.text and expired not in caplog.text
    api.get_research_status.assert_not_called()


@pytest.mark.parametrize("problem,code", [
    ("missing_run", 404), ("missing_file", 404), ("corrupt", 404), ("wrong_id", 404),
    ("empty", 404), ("WRITING", 409), ("FAILED", 409), ("OUTPUT_POLICY_FAILED", 409),
    ("database", 503), ("secret", 503), ("sql", 409), ("credential", 409),
])
def test_availability_rechecked_on_both_routes(report, problem, code, monkeypatch):
    client, path = report
    token = client.post(f"/reports/{path.stem}/share").json()["token"]
    if problem == "missing_run":
        api.get_research_status.return_value = None
    elif problem == "missing_file":
        path.unlink()
    elif problem == "corrupt":
        path.write_text("{")
    elif problem == "database":
        api.get_research_status.side_effect = SQLAlchemyError("private details")
    elif problem == "secret":
        monkeypatch.delenv("JWT_SECRET_KEY")
    elif problem in ("wrong_id", "empty", "sql", "credential"):
        data = json.loads(path.read_text())
        if problem == "wrong_id":
            data["run_id"] = str(uuid4())
        else:
            data["markdown_report"] = {"empty": " ", "sql": "SELECT * FROM private_table",
                                       "credential": "password=private"}[problem]
        path.write_text(json.dumps(data))
    else:
        api.get_research_status.return_value = {"status": problem}
    for response in (client.post(f"/reports/{path.stem}/share"),
                     client.get("/shared/reports", headers=bearer(token))):
        assert response.status_code == code
        assert response.headers["cache-control"] == "no-store"
        assert "private" not in response.text and "token" not in response.json()


def test_legacy_database_citation(report):
    client, path = report
    data = json.loads(path.read_text())
    data["markdown_report"] = MARKDOWN + " [Source: Database query result (SELECT * FROM t), credibility: N/A]"
    path.write_text(json.dumps(data))
    token = client.post(f"/reports/{path.stem}/share").json()["token"]
    response = client.get("/shared/reports", headers=bearer(token))
    assert response.json()["markdown_report"] == MARKDOWN + " [Source: Internal database]"
