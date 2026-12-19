from unittest.mock import Mock

import fact_checker_agent as fc


def test_matching_preserves_values_and_units():
    assert fc._matching_text("Q3 year‑over‑year -12.5 per cent") == "third quarter year-over-year -12.5%"
    assert fc._matching_text("12.5%") != fc._matching_text("12.5")


def test_clause_matching_keeps_original_and_source_filter(monkeypatch):
    tokenizer = Mock()
    tokenizer.encode.side_effect = str.split
    monkeypatch.setattr(fc.AutoTokenizer, "from_pretrained", lambda *a, **kw: tokenizer)
    monkeypatch.setattr(fc.RecursiveCharacterTextSplitter, "from_huggingface_tokenizer", Mock())
    clause = "Operating costs for the entire group rose by 12 percent in Q3."
    text = "Sales declined; " + clause
    docs = fc.prepare_verification_documents({"allowed": {
        "content": text, "source_type": "web", "verification_method": "saved_source_retrieval"}})
    assert {d.metadata["original"] for d in docs} == {text, clause}
    store = Mock()
    match = next(d for d in docs if d.metadata["original"] == clause)
    store.similarity_search_with_score.return_value = [(match, 0.84)]
    result = fc.calculate_similarity(clause, ["allowed"], store)
    args = store.similarity_search_with_score.call_args.kwargs
    assert args["query"] == match.page_content
    assert args["filter"].must[0].match.any == ["allowed"]
    assert result["matched_content"] == clause
    assert result["similarity_score"] < fc.SIMILARITY_THRESHOLD == 0.85
