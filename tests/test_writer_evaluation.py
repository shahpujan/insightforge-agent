"""Scripted Writer responses. No real model, workflow, database or retrieval calls."""
import json
from pathlib import Path
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_groq import ChatGroq

import evaluate_writer as suite
import writer_agent as writer
import writer_snapshot as store


def claim(text, eid):
    return {"statement": text, "evidence_ids": [eid]}


def report(inputs, findings):
    tasks = [t for t in inputs["research_tasks"] if t["source_type"] != "entity_extraction"]
    sections = [dict(task_id=t["id"], heading=t["query"], claims=findings.get(t["id"], []))
                for t in tasks]
    return dict(executive_summary=[next(c for s in sections for c in s["claims"])],
                sections=sections, gaps_and_limitations=[
                    s["task_id"] + ": Available evidence does not resolve this question."
                    for s in sections if not s["claims"]])


def edit(key, text, eid=None):
    return dict(edits=[dict(location=key, statement=text, evidence_ids=[eid] if eid else [])])


def response(data):
    msg = AIMessage(content=json.dumps(data), response_metadata={"model_name": "mock", "finish_reason": "stop"},
                    usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120})
    return ChatResult(generations=[ChatGeneration(message=msg)])


def scripts(name, inputs):
    ok = {"errors": []}
    items, _ = writer.prepare_writer_evidence(inputs["evidence_bundle"])
    facts = [claim(item["claim"], item["evidence_id"]) for item in items]
    if name == "automotive":
        return [report(inputs, {"T2": [facts[2]]}), ok]
    if name == "higher_education":
        # E003 in the failed run supports 10.7% and the cohort in the excerpt.
        assert "10.7" in items[2]["evidence_excerpt"]
        assert "lowest" not in items[2]["evidence_excerpt"]
        bad = claim("Domestic bachelor attrition was 19.8% in 2024, the lowest in ten years.", "E003")
        fixed = "Domestic commencing bachelor attrition was 10.7% for the 2024 cohort"
        return [report(inputs, {"T1": [facts[0], bad], "T2": [facts[12]]}),
                edit("T1.2", fixed + ", the lowest in ten years.", "E003"),
                {"errors": ["[T1.2] The excerpt does not establish lowest in ten years."]},
                edit("T1.2", fixed + ".", "E003"), ok]
    if name == "banking":
        bad = claim("Online completion reached 82% in 2023.", "E002")
        return [report(inputs, {"T1": [facts[0]], "T2": [bad], "T3": [facts[2]]}),
                edit("T2.1", facts[1]["statement"], "E002"), ok]
    if name == "healthcare":
        bad = claim("The scheduling pilot increased patient satisfaction.", "E001")
        return [report(inputs, {"T1": [facts[0]], "T2": [facts[1]], "T3": [bad]}),
                {"errors": ["[T3.1] No evidence of satisfaction."]}, edit("T3.1", None), ok]
    return [report(inputs, {"T1": [dict(statement="Reported return rates conflict at 12% and 15%.",
                                         evidence_ids=["E001"])], "T2": [facts[1]], "T3": [facts[2]]}), ok]


def test_repeated_numeric_gap_and_unsupported_claim_corrected_together():
    inputs = suite.synthetic_inputs("retail")
    items, _ = writer.prepare_writer_evidence(inputs["evidence_bundle"])
    good = claim(items[0]["claim"], "E001")
    bad = claim("A sample was posted online.", "E002")
    draft = report(inputs, {"T1": [good], "T2": [bad]})
    draft["executive_summary"].append(bad)
    draft["gaps_and_limitations"].append("Volume beyond 14 million records is unclear.")
    gap = f"gap.{len(draft['gaps_and_limitations'])}"
    replies = [
        draft, edit(gap, "Total volume beyond 14 million remains unclear."),
        {"errors": ["[summary.2] Unsupported publication.", "[T2.1] Unsupported publication."]},
        {"edits": [*edit(gap, "The total volume remains unclear.")["edits"],
                   *edit("summary.2", None)["edits"], *edit("T2.1", None)["edits"]]},
        {"errors": []},
    ]
    with patch.object(ChatGroq, "_generate", side_effect=map(response, replies)) as calls:
        result = suite.run_writer_with_retries(writer.write_report, llm=offline_model(), **inputs)
    assert calls.call_count == 5
    assert result["structured_report"]["executive_summary"] == [good]
    assert "posted online" not in result["markdown_report"]
    assert "14 million" not in result["markdown_report"]


def offline_model():
    return ChatGroq(model="openai/gpt-oss-120b", api_key="offline", max_retries=0)


def mocked_batch():
    replies = [response(data) for name, _, inputs in suite.cases() for data in scripts(name, inputs)]
    with patch.object(ChatGroq, "_generate", side_effect=replies) as calls:
        rows = suite.run_batch(offline_model(), mode="mock")
        assert calls.call_count == len(replies)
    return rows


def test_five_briefs(tmp_path, monkeypatch):
    # Snapshot inputs stay read-only. Direct the evaluation outputs to a temporary directory.
    inputs = list(suite.cases())
    monkeypatch.setattr(suite, "cases", lambda: iter(inputs))
    monkeypatch.setattr(store, "ROOT", tmp_path)
    rows = mocked_batch()
    assert len(rows) == 5 and all(r["status"] == "PASS" for r in rows)
    assert [r["attempts"] for r in rows] == [1, 3, 2, 2, 1]
    education = rows[1]
    assert education["corrected"] == 1 and education["removed"] == 0
    assert "19.8%" in str(education["history"][0]["errors"])
    assert "lowest in ten years" in str(education["history"][1]["errors"])
    assert "lowest in ten years" not in education["final_report"]
    assert "10.7%" in education["final_report"]
    assert education["input_tokens"] == 500 and education["output_tokens"] == 100
    assert rows[3]["removed"] == 1 and "T3: A proposed finding was omitted" in rows[3]["final_report"]
    assert "Conflicting evidence: unresolved" in rows[4]["final_report"]
    assert "Conflicting: [Source:" in rows[4]["final_report"]
    directory = next((tmp_path / "evaluations").iterdir())
    assert json.loads((directory / "results.json").read_text())["results"] == rows
    assert (directory / "summary.md").exists()
    assert len(list(directory.glob("*.md"))) == 6


def test_failed_pdf_task_keeps_grounded_web_findings():
    inputs = store.load_writer_snapshot("792aa56c-7ce6-4788-a1a9-6f87f632d1a0")
    # This older snapshot predates failure IDs. Reproduce the recorded task status.
    inputs["synthesis_metadata"]["failed_task_ids"] = ["T1"]
    coverage = inputs["synthesis_metadata"]["token_budget"]["coverage_after"]
    assert coverage["T1"]["evidence_count"] == 0
    items, _ = writer.prepare_writer_evidence(inputs["evidence_bundle"])
    findings = {}
    for task in ("T2", "T3"):
        item = next(i for i in items if i["primary_source_id"] in coverage[task]["source_ids"])
        findings[task] = [claim(item["claim"], item["evidence_id"])]
    draft = report(inputs, findings)
    with patch.object(ChatGroq, "_generate", side_effect=map(response, [draft, {"errors": []}])) as calls:
        output = writer.write_report(llm=offline_model(), **inputs)
    summary, rest = output["markdown_report"].split("## ", 1)
    for part in (summary, rest.split("Gaps & Limitations")[1]):
        assert "T1 (uploaded documents)" in part and "comparison" in part and "failed" in part
    assert output["structured_report"]["sections"] == draft["sections"]
    review = calls.call_args.args[0]
    assert "Accept a disclosed partial answer" in review[0].content
    assert json.loads(review[-1].content)["synthesis_context"]["failed_task_ids"] == ["T1"]


def test_gpt_scope_labels_and_pricing_gap_correction():
    inputs = store.load_writer_snapshot("a7fb8c0d-2707-4b5f-b19c-98b1a60abf33")
    items, _ = writer.prepare_writer_evidence(inputs["evidence_bundle"])
    budget = inputs["synthesis_metadata"]["token_budget"]
    findings = {}
    for task, coverage in budget["coverage_after"].items():
        item = next(i for i in items if i["primary_source_id"] in coverage["source_ids"])
        findings[task] = [claim(item["claim"], item["evidence_id"])]
    draft = report(inputs, findings)
    draft["gaps_and_limitations"] = [
        "The retrieved evidence does not include token limits for GPT‑4 and GPT‑4 Turbo.",
        "T2: Some evidence was omitted during synthesis.",
        "T3: Some evidence was omitted during synthesis.",
        "The retrieved evidence does not contain pricing information per 1k tokens for GPT‑3.5, GPT‑4, GPT‑4 Turbo, or GPT‑4o.",
    ]
    price = edit("gap.4", "T4: Retained evidence does not establish complete token pricing for GPT‑3.5 and GPT‑4o.")
    review = {"errors": ["[gap.1] Token limits were retrieved but omitted during synthesis."]}
    limits = edit("gap.1", "T1: Some GPT‑4 Turbo specifications were omitted during synthesis.")
    replies = [draft, price, review, limits, {"errors": []}]
    with patch.object(ChatGroq, "_generate", side_effect=map(response, replies)) as calls:
        result = suite.run_writer_with_retries(writer.write_report, llm=offline_model(), **inputs)
    targets = json.loads(calls.call_args_list[1].args[0][-1].content)["failed"]
    assert list(targets) == ["gap.4"] and "['1000']" in targets["gap.4"]["errors"][0]
    assert result["structured_report"]["sections"] == draft["sections"]
    assert limits["edits"][0]["statement"] in result["markdown_report"]
    assert result["structured_report"]["gaps_and_limitations"][3] == price["edits"][0]["statement"]
    assert "1k tokens" not in result["markdown_report"].split("## Gaps & Limitations")[1]


@pytest.mark.parametrize("gap", ["GPT-4 costs $49.", "GPT-4 improved by 12%.", "GPT-4 supports 8000 tokens.",
                                 "GPT-4% growth", "Missing details for GPT-99."])
def test_gpt_label_does_not_authorize_other_numbers(gap):
    inputs = suite.synthetic_inputs("banking")
    inputs["research_brief"] = "Compare GPT-4 applications in banking"
    draft = report(inputs, {"T1": [claim("Applications rose.", "E001")]})
    draft["gaps_and_limitations"] = [gap]
    with patch.object(ChatGroq, "_generate", return_value=response(draft)) as calls:
        with pytest.raises(ValueError, match="Uncited numerical values"):
            writer.write_report(llm=offline_model(), **inputs)
    assert calls.call_count == 1


@pytest.mark.parametrize("period", ["Semester 1", "Semester 1", "first semester", "Semester 2",
                                    "Semester 1.5", "Semester 1%", "Semester 1 with 87 students"])
def test_semester_scope_only_in_gaps(period):
    inputs = store.load_writer_snapshot("b757c0db-a918-4cab-9253-0bae307aed29")
    items, _ = writer.prepare_writer_evidence(inputs["evidence_bundle"])
    draft = report(inputs, {"T2": [claim(items[0]["claim"], "E001")]})
    draft["gaps_and_limitations"] = [f"T2: {period} covers only part of the academic year."]
    with patch.object(ChatGroq, "_generate", side_effect=map(response, [draft, {"errors": []}])) as calls:
        if period in ("Semester 1", "Semester 1", "first semester"):
            writer.write_report(llm=offline_model(), **inputs)
            assert calls.call_count == 2
        else:
            with pytest.raises(ValueError, match="Uncited numerical"):
                writer.write_report(llm=offline_model(), **inputs)
            assert calls.call_count == 1


@pytest.mark.parametrize("bad_gap", [edit("gap.1", None), edit("gap.1", "No metadata.", "E001")])
def test_pdf_metadata_gap_is_preserved_and_reviewed(bad_gap):
    inputs = store.load_writer_snapshot("c04a6587-a4e2-4a8d-861d-ef3d22c70a2d")
    draft = report(inputs, {"T2": [claim("The committee reviews student consultation.", "E002")]})
    draft["executive_summary"] = [claim("The committee reviews student engagement.", "E002")]
    draft["gaps_and_limitations"] = ["Task T1 could not provide a title because the document lacks metadata."]
    replies = [draft, {"errors": ["[summary.1] Engagement is unsupported."]},
               edit("summary.1", "The committee reviews student consultation.", "E002"),
               {"errors": ["[gap.1] Absence of metadata is unsupported."]}, bad_gap, {"errors": []}]
    with patch.object(ChatGroq, "_generate", side_effect=map(response, replies)) as calls:
        output = suite.run_writer_with_retries(writer.write_report, llm=offline_model(), **inputs)
    final = json.loads(calls.call_args.args[0][-1].content)["report"]
    assert "could not verify" in final["gaps_and_limitations"][0]
    assert output["structured_report"]["sections"] == draft["sections"]
    assert "student engagement" not in output["markdown_report"]


@pytest.mark.parametrize("final_errors", [[], ["[report] Insufficient evidence for a meaningful answer."]])
def test_final_semantic_errors_removed_once_and_fully_reviewed(final_errors):
    inputs = store.load_writer_snapshot("e651cc2b-4e50-4b93-ac31-f77e22b0b0a0")
    good = claim("Claude Fable scored 65.", "E006")
    draft = report(inputs, {"T3": [good, claim("Claude Opus had lower accuracy.", "E020")]})
    draft["executive_summary"] = [claim("Claude Opus scored 65.", "E006"),
                                  claim("OpenAI had higher costs.", "E007")]
    draft["gaps_and_limitations"] = ["T1: First gap.", "T2: Second gap."]
    replies = [draft, {"errors": ["[gap.1] Clarify scope."]}, edit("gap.1", "T1: Scope is limited."),
               {"errors": ["[gap.2] Clarify scope."]}, edit("gap.2", "T2: Scope is limited."),
               {"errors": ["[summary.1] Wrong entity.", "[summary.2] Reversed cost comparison.",
                           "[T3.2] Wrong metric."]}, {"errors": final_errors}]
    with patch.object(ChatGroq, "_generate", side_effect=map(response, replies)) as calls:
        row = suite.evaluate("models", "saved", inputs, offline_model())
    assert calls.call_count == 7 and row["attempts"] == 3
    assert row["status"] == ("FAIL" if final_errors else "PASS")
    reviewed = json.loads(calls.call_args.args[0][-1].content)["report"]
    assert [c["statement"] for c in reviewed["executive_summary"]] == [good["statement"]]
    assert len(reviewed["sections"][2]["claims"]) == 1
    assert any("omitted" in gap for gap in reviewed["gaps_and_limitations"])


def test_unrelated_prior_report_is_disclosed_without_citing_it():
    inputs = suite.synthetic_inputs("healthcare")
    inputs["research_tasks"][2]["source_type"] = "prior_report"
    inputs["synthesis_metadata"]["prior_report_without_findings"] = True
    items, _ = writer.prepare_writer_evidence(inputs["evidence_bundle"])
    draft = report(inputs, {f"T{i}": [claim(c["claim"], c["evidence_id"])] for i, c in enumerate(items, 1)})
    with patch.object(ChatGroq, "_generate", side_effect=map(response, [draft, {"errors": []}])):
        output = writer.write_report(llm=offline_model(), **inputs)
    assert "prior report yielded no relevant findings" in output["markdown_report"]
    assert output["structured_report"]["sections"] == draft["sections"]


@pytest.mark.parametrize("words", [150, 151])
def test_bmw_summary_correction_respects_word_limit(words):
    inputs = store.load_writer_snapshot("0dc3a1a3-503c-4848-96ab-658ba5cfce42")
    items, _ = writer.prepare_writer_evidence(inputs["evidence_bundle"])
    kept = claim(items[0]["claim"], "E001")
    draft = report(inputs, {"T1": [kept]})
    draft["executive_summary"] = [kept, claim("BMW led the market.", "E002")]
    replacement = " ".join(["BMW"] * (words - len(kept["statement"].split())))
    replies = [draft, {"errors": ["[summary.2] Unsupported ranking."]},
               edit("summary.2", replacement, "E002"), {"errors": []}]
    with patch.object(ChatGroq, "_generate", side_effect=map(response, replies)) as calls:
        output = suite.run_writer_with_retries(writer.write_report, llm=offline_model(), **inputs)
    summary = output["structured_report"]["executive_summary"]
    assert summary == ([kept] if words > 150 else [kept, claim(replacement, "E002")])
    assert ("word limit" in output["markdown_report"]) == (words > 150)
    assert output["structured_report"]["sections"] == draft["sections"]
    reviewed = json.loads(calls.call_args.args[0][-1].content)["report"]
    assert len(reviewed["executive_summary"]) == len(summary)


def test_complete_report_has_no_partial_warning():
    inputs = suite.synthetic_inputs("banking")
    items, _ = writer.prepare_writer_evidence(inputs["evidence_bundle"])
    draft = report(inputs, {f"T{i}": [claim(c["claim"], c["evidence_id"])] for i, c in enumerate(items, 1)})
    with patch.object(ChatGroq, "_generate", side_effect=map(response, [draft, {"errors": []}])):
        output = writer.write_report(llm=offline_model(), **inputs)
    assert "Partial report" not in output["markdown_report"]


def test_empty_bundle_stops_before_generation():
    inputs = suite.synthetic_inputs("banking")
    inputs["evidence_bundle"].sections.clear()
    with patch.object(ChatGroq, "_generate") as generate:
        with pytest.raises(ValueError, match="No usable evidence"):
            writer.write_report(llm=offline_model(), **inputs)
    generate.assert_not_called()


def test_partial_report_cannot_invent_a_comparison():
    inputs = suite.synthetic_inputs("healthcare")
    inputs["synthesis_metadata"] = {"failed_task_ids": ["T3"]}
    draft = report(inputs, {"T1": [claim("Attendance improved more than satisfaction.", "E001")]})
    reject = {"errors": ["[T1.1] Unsupported comparison."]}
    with patch.object(ChatGroq, "_generate", side_effect=map(response, [draft, reject])):
        with pytest.raises(ValueError, match="Unsupported comparison"):
            writer.write_report(llm=offline_model(), **inputs)


def test_preserves_other_claims_and_rechecks_entire_draft():
    inputs = suite.synthetic_inputs("banking")
    draft, fix, ok = scripts("banking", inputs)
    invented = edit("T2.1", "Online completion caused record profits.", "E002")
    reject = {"errors": ["[T2.1] Invented causation."]}
    with patch.object(ChatGroq, "_generate", side_effect=map(response, [draft, invented, reject, fix, ok])) as calls:
        output = suite.run_writer_with_retries(writer.write_report, llm=offline_model(), **inputs)
    result = output["structured_report"]
    assert result["executive_summary"] == draft["executive_summary"]
    assert result["sections"][0] == draft["sections"][0]
    assert result["sections"][2] == draft["sections"][2]
    assert "record profits" not in output["markdown_report"]
    for index in (1, 3):
        prompt = json.loads(calls.call_args_list[index].args[0][-1].content)
        assert list(prompt["failed"]) == ["T2.1"]
    for index in (2, 4):
        prompt = json.loads(calls.call_args_list[index].args[0][-1].content)
        assert len(prompt["report"]["sections"]) == 3


@pytest.mark.parametrize("bad_edit", [
    edit("T1.1", "Touch an unrelated claim.", "E002"),
    edit("T2.1", "Unsupported citation.", "E999"),
    edit("T2.1", "The rate was 99%.", "E002"),
    {"edits": []},
])
def test_bad_edits_never_publish(bad_edit):
    inputs = suite.synthetic_inputs("banking")
    draft = scripts("banking", inputs)[0]
    with patch.object(ChatGroq, "_generate", side_effect=map(response, [draft, bad_edit, bad_edit])) as calls:
        row = suite.evaluate("banking", "SYNTHETIC", inputs, offline_model())
    assert calls.call_count == row["attempts"] == 3
    assert row["status"] == "FAIL" and row["final_report"] is None
    assert row["history"][-1]["errors"]


def test_wrong_citation_requires_an_explicit_reviewed_edit():
    inputs = suite.synthetic_inputs("banking")
    draft, _, ok = scripts("banking", inputs)
    statement = "In 2025, 72% of online applicants completed identity verification."
    draft["sections"][1]["claims"] = [claim(statement, "E001")]
    fix = edit("T2.1", statement, "E002")
    with patch.object(ChatGroq, "_generate", side_effect=map(response, [draft, fix, ok])) as calls:
        output = suite.run_writer_with_retries(writer.write_report, llm=offline_model(), **inputs)
    assert calls.call_count == 3
    assert output["structured_report"]["sections"][1]["claims"] == [claim(statement, "E002")]


def test_unlocated_rejection_cannot_pass_by_retrying_the_same_review():
    inputs = suite.synthetic_inputs("retail")
    draft, ok = scripts("retail", inputs)
    with patch.object(ChatGroq, "_generate", side_effect=map(response, [
            draft, {"errors": ["Unsupported conclusion."]}, ok])) as calls:
        row = suite.evaluate("retail", "SYNTHETIC", inputs, offline_model())
    assert row["status"] == "FAIL" and calls.call_count == 2


def test_removing_all_findings_fails_closed():
    inputs = suite.synthetic_inputs("healthcare")
    draft = report(inputs, {"T1": [claim("Unsupported finding.", "E001")]})
    errors = {"errors": ["[T1.1] Unsupported finding.", "[summary.1] Unsupported finding."]}
    remove = {"edits": [*edit("T1.1", None)["edits"], *edit("summary.1", None)["edits"]]}
    with patch.object(ChatGroq, "_generate", side_effect=map(response, [draft, errors, remove, remove])):
        row = suite.evaluate("healthcare", "SYNTHETIC", inputs, offline_model())
    assert row["status"] == "FAIL" and row["final_report"] is None
    assert "no meaningful" in str(row["history"][-1]["errors"])


@pytest.fixture
def pdf_run():
    # Original input only. Rejected model drafts were not saved, so script those below.
    inputs = store.load_writer_snapshot("6a406fed-4880-4270-bca7-03f52896d527")
    _, lookup = writer.prepare_writer_evidence(inputs["evidence_bundle"])
    def fact(eid):
        return claim(lookup[eid]["claim"], eid)
    draft = report(inputs, {"T1": [fact("E006")], "T2": [fact("E012"), fact("E011")],
                            "T3": [fact("E010")]})
    return inputs, draft


def test_pdf_zero_direct_coverage_still_has_shared_risk_evidence(pdf_run):
    inputs, draft = pdf_run
    budget = inputs["synthesis_metadata"]["token_budget"]
    assert budget["coverage_before"]["T2"]["evidence_count"] == 0
    assert budget["coverage_after"]["T2"]["evidence_count"] == 0
    assert not budget["omitted"]
    _, lookup = writer.prepare_writer_evidence(inputs["evidence_bundle"])
    for eid in ("E011", "E012"):
        source = lookup[eid]["primary_source_id"]
        assert inputs["source_lookup"][source]["metadata"]["page"] == 3
        assert all(source in budget["coverage_after"][task]["source_ids"] for task in ("T1", "T3"))
    assert "R-04" in lookup["E012"]["evidence_excerpt"]
    draft["gaps_and_limitations"] = ["T2: The PDF does not discuss risks."]
    rejection = {"errors": ["[gap.1] Risk and mitigation are in E012 and E011."]}
    fix = edit("gap.1", "T2: The cited passages do not establish mitigation effectiveness.")
    with patch.object(ChatGroq, "_generate", side_effect=map(response, [draft, rejection, fix, {"errors": []}])) as calls:
        output = suite.run_writer_with_retries(writer.write_report, llm=offline_model(), **inputs)
    correction = json.loads(calls.call_args_list[2].args[0][-1].content)
    assert correction["coverage"]["T2"]["evidence_count"] == 0
    assert output["structured_report"]["sections"] == draft["sections"]
    assert "T2: Coverage may be incomplete. Any findings rely on evidence collected for other tasks." in output["markdown_report"]
    assert "does not discuss risks" not in output["markdown_report"]


def test_pdf_risk_identifier_in_summary_section_and_gap(pdf_run):
    inputs, draft = pdf_run
    risk = claim("Risk R‑04 concerns incorrect student advice from generative AI.", "E012")
    draft["executive_summary"].append(risk)
    draft["sections"][1]["claims"][0] = risk
    draft["gaps_and_limitations"] = ["T2: The available passages cover Risk R-04 and its mitigations."]
    with patch.object(ChatGroq, "_generate", side_effect=map(response, [draft, {"errors": []}])) as calls:
        output = suite.run_writer_with_retries(writer.write_report, llm=offline_model(), **inputs)
    assert calls.call_count == 2
    assert output["structured_report"]["executive_summary"] == draft["executive_summary"]
    assert "No retained evidence was linked directly" not in output["markdown_report"]


@pytest.mark.parametrize("text,eid", [
    ("Risk R‑04 concerns incorrect advice.", "E011"),
    ("Risk R-05 concerns incorrect advice.", "E012"),
    ("Risk R-04 affected 500 students.", "E012"),
    ("The change was -04.", "E012"),
    ("The change was R-04%.", "E012"),
    ("The change was R-04 percent.", "E012"),
    ("The amount was R-04.04.", "E012"),
])
def test_pdf_risk_code_does_not_authorize_other_values(pdf_run, text, eid):
    inputs, draft = pdf_run
    draft["sections"][1]["claims"][0] = claim(text, eid)
    with patch.object(ChatGroq, "_generate", return_value=response(draft)) as calls:
        with pytest.raises(ValueError, match="Unsupported numerical values"):
            writer.write_report(llm=offline_model(), **inputs)
    assert calls.call_count == 1


def test_pdf_repeat_failure_removed_and_remaining_claims_rechecked(pdf_run):
    inputs, draft = pdf_run
    claims = draft["sections"][1]["claims"]
    claims.insert(0, claim("Mitigation is guaranteed.", "E011"))
    claims.insert(1, claim("The pilot eliminated all incorrect advice.", "E012"))
    reject = {"errors": ["[T2.1] No guarantee.", "[T2.2] No outcome measured."]}
    edits = {"edits": [*edit("T2.1", None)["edits"],
                       *edit("T2.2", "The pilot prevented incorrect advice.", "E012")["edits"]]}
    # T2.2 moved to T2.1. Remove only that rejected edit, retaining both grounded claims.
    replies = [draft, reject, edits, {"errors": ["[T2.1] Prevention still unsupported."]}, {"errors": []}]
    with patch.object(ChatGroq, "_generate", side_effect=map(response, replies)) as calls:
        output = suite.run_writer_with_retries(writer.write_report, llm=offline_model(), **inputs)
    assert calls.call_count == 5
    final_review = json.loads(calls.call_args_list[-1].args[0][-1].content)
    assert final_review["brief"] == inputs["research_brief"]
    assert len(final_review["report"]["sections"]) == 3
    result = output["structured_report"]
    assert result["executive_summary"] == draft["executive_summary"]
    assert result["sections"][0] == draft["sections"][0]
    assert result["sections"][2] == draft["sections"][2]
    assert result["sections"][1]["claims"] == claims[2:]
    assert "proposed finding was omitted" in output["markdown_report"]
    assert "prevented incorrect advice" not in output["markdown_report"]


def test_pdf_unchanged_unsupported_claim_is_removed_before_review(pdf_run):
    inputs, draft = pdf_run
    unsupported = "The committee eliminated every risk."
    draft["sections"][1]["claims"].append(claim(unsupported, "E012"))
    replies = [draft, {"errors": ["[T2.3] No outcome measured."]},
               edit("T2.3", unsupported, "E012"), {"errors": []}]
    with patch.object(ChatGroq, "_generate", side_effect=map(response, replies)) as calls:
        output = suite.run_writer_with_retries(writer.write_report, llm=offline_model(), **inputs)
    assert calls.call_count == 4
    assert unsupported not in output["markdown_report"]
    assert "T2: A proposed finding was omitted" in output["markdown_report"]
    assert output["structured_report"]["sections"][1]["claims"] == draft["sections"][1]["claims"][:2]


def test_pdf_removal_cannot_publish_a_report_rejected_as_insufficient(pdf_run):
    inputs, draft = pdf_run
    draft["sections"][1]["claims"] = [claim("No risk remains.", "E012")]
    replies = [draft, {"errors": ["[T2.1] Unsupported conclusion."]}, edit("T2.1", None),
               {"errors": ["Report no longer answers the brief meaningfully."]}]
    with patch.object(ChatGroq, "_generate", side_effect=map(response, replies)):
        with pytest.raises(ValueError, match="no longer answers"):
            suite.run_writer_with_retries(writer.write_report, llm=offline_model(), **inputs)


@pytest.mark.parametrize("sector,eid,statement,unsupported", [
    ("automotive", "E001", "European registrations rose in 2099.", "2099"),
    ("automotive", "E001", "Tesla's European market share was 83.76%.", "83.76%"),
    ("automotive", "E001", "The Model Y cost €47,913.", "47913"),
    ("banking", "E002", "In 2025, 91% completed verification.", "91%"),
    ("banking", "E001", "The bank reported $8,125,000 in revenue.", "8125000"),
    ("banking", "E002", "There were 72 applicants.", "72"),
    ("retail", "E001", "The return rate was 15.8%.", "15.8%"),
    ("retail", "E002", "The unit price fell to $39.95.", "39.95"),
    ("retail", "E003", "Loyalty rewards launched in May 2024.", "2024"),
])
def test_web_unsupported_numbers_rejected_before_semantic_review(sector, eid, statement, unsupported):
    inputs = (store.load_writer_snapshot(suite.SAVED[sector]) if sector == "automotive"
              else suite.synthetic_inputs(sector))
    draft = report(inputs, {"T1": [claim(statement, eid)]})
    with patch.object(ChatGroq, "_generate", return_value=response(draft)) as calls:
        with pytest.raises(ValueError, match="Unsupported numerical values") as exc:
            writer.write_report(llm=offline_model(), **inputs)
    assert f"['{unsupported}']" in str(exc.value)
    assert calls.call_count == 1


@pytest.mark.parametrize("run_id", [
    "0e69eca7-af50-4cd7-9be6-20104ad6b3fc",
    "21a2811a-966c-4ec1-9a6e-329d781ba475",
    "7c33cdcf-ac24-4c14-bf0d-7ddc857e7ac3",
    "aa2bcee5-f079-4ec7-8a20-6fa3c4e2b321",
    "04450ff4-0ab0-4031-bfec-50c60c190d51",
    "391f2139-d838-4474-a96e-354e6611c152",
    "8a65b843-8745-4551-b68f-ea5748829d29",
    "8d989cf0-2499-4a90-984a-2e1f8b690f11",
])
def test_saved_web_report_grounding(run_id):
    path = Path(__file__).resolve().parents[1] / "data" / "reports" / f"{run_id}.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    output = saved["writer_output"]
    assert output["writer_metadata"]["grounding_validation"] == "passed"
    assert any(task["source_type"] == "web_search" for task in saved["research_tasks"])
    draft = writer.WriterReport.model_validate(output["structured_report"])
    lookup = output["evidence_lookup"]
    sources = {sid: source for item in lookup.values() for sid, source in item.get("source_provenance", {}).items()}
    # Recheck the complete saved draft. Only the semantic reviewer is mocked.
    with patch.object(ChatGroq, "_generate", return_value=response({"errors": []})) as calls:
        errors = writer.validate_writer_grounding(offline_model(), draft, lookup, saved["research_tasks"],
                                                  sources, saved["synthesis_metadata"], saved["research_brief"])
    assert not errors, [error[:90] for error in errors]
    assert calls.call_count == 1


if __name__ == "__main__":
    results = mocked_batch()
    raise SystemExit(int(any(r["status"] != "PASS" for r in results)))
