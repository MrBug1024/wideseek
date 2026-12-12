"""Counterfactual rank votes, blinded evidence, shared qrels and empty rankings."""
import json
import math

import pytest

from wideseek.eval.blind import Page, prepare, rrf, score
from wideseek.eval.runner import evaluate_case


def page(slug, evidence=""):
    return Page(url=f"https://example.org/{slug}", title=slug, evidence=evidence)


def test_duplicate_votes_do_not_outvote_independent_lists():
    a, b = page("entry-a"), page("entry-b")
    sources = {"engine-a": [a, a, b], "engine-a@translated": [a],
               "searxng:engine-a@round2": [a], "engine-b": [b]}
    assert rrf(sources, 60) == [b, a]
    assert rrf(dict(reversed(sources.items())), 60) == [b, a]


def test_url_metrics_use_all_references_and_separate_domains():
    first, second = page("view?id=1"), page("view?id=2")
    case = {"relevant_urls": [first.url, second.url], "preferred_domains": ["example.org"]}
    results = [page("off-topic").model_dump(), second.model_dump(), second.model_dump()]
    m = evaluate_case(case, results, 3)
    assert m["domain_hit_at_k"] and m["hits"] == 1 and m["recall"] == m["mrr"] == 0.5
    assert m["ndcg"] == pytest.approx((1 / math.log2(3)) / (1 + 1 / math.log2(3)))
    domain_case = evaluate_case({"preferred_domains": ["example.org"]}, results, 3)
    assert domain_case["domain_hit_at_k"] and domain_case["mrr"] is None and domain_case["ndcg"] is None


def test_blind_round_trip_with_different_excerpts_and_a_missing_run(tmp_path):
    supported = page("document", "Evidence passage").model_dump()
    mention = page("document", "An unrelated passage").model_dump()
    other = page("another", "Other passage").model_dump()
    snapshot = tmp_path / "snapshot.jsonl"
    cases = [{"query": "first question", "sources": {"index": [supported]},
              "runs": {"system-a": [mention, mention], "system-b": [other, supported]}},
             {"query": "second question", "sources": {}, "runs": {"system-a": [], "system-b": []}}]
    snapshot.write_text("\n".join(map(json.dumps, cases)), encoding="utf-8")
    folder = tmp_path / "blind"
    assert prepare(snapshot, folder, seed=7) == 3
    with pytest.raises(FileExistsError):
        prepare(snapshot, folder)
    with pytest.raises(ValueError, match="complete"):
        score(folder)
    sheet = folder / "review.jsonl"
    rows = [json.loads(line) for line in sheet.read_bytes().splitlines()]
    assert all(set(row) == {"id", "query", "include_domains", "exclude_domains", "page", "grade", "supported", "wrong_target"}
               for row in rows)
    for row in rows:
        correct = row["page"] == supported
        row.update(grade=3 if correct else 1, wrong_target=False, supported=correct)
    def write(items):
        sheet.write_text("\n".join(map(json.dumps, items)), encoding="utf-8")
    write(list(reversed(rows)))
    scores = score(folder)
    assert scores["rrf"]["queries"] == 2
    assert scores["rrf"]["supported_at_3"] == scores["system-b"]["supported_at_3"] == 0.5
    assert scores["system-a"]["supported_at_3"] == 0
    assert scores["system-a"]["ndcg"] < scores["system-b"]["ndcg"] < scores["rrf"]["ndcg"]
    write(rows[:-1])
    with pytest.raises(ValueError, match="incomplete"):
        score(folder)
    rows[0]["query"] = "a different question"
    write(rows)
    with pytest.raises(ValueError, match="edited"):
        score(folder)


def test_scoped_questions_remain_distinct_and_visible_to_reviewers(tmp_path):
    doc = page("entry").model_dump()
    base = {"query": "same question", "sources": {}, "runs": {"search": [doc]}}
    scopes = [{"include_domains": ["example.org"]}, {"exclude_domains": ["example.net"]}]
    src = tmp_path / "input.jsonl"
    src.write_text("\n".join(json.dumps({**base, **scope}) for scope in scopes), encoding="utf-8")
    out = tmp_path / "review"
    assert prepare(src, out) == 2
    sheet = out / "review.jsonl"
    rows = [json.loads(line) for line in sheet.read_bytes().splitlines()]
    assert any(row["include_domains"] == ["example.org"] for row in rows)
    assert any(row["exclude_domains"] == ["example.net"] for row in rows)
    for row in rows:
        row.update(grade=0, supported=False, wrong_target=False)
    rows[0]["include_domains"] = ["example.com"]
    sheet.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    with pytest.raises(ValueError, match="edited"):
        score(out)


def test_unknown_snapshot_fields_rejected_before_writing(tmp_path):
    source = tmp_path / "input.jsonl"
    source.write_text(json.dumps({"query": "synthetic", "sources": {}, "runs": {"a": []},
                                  "account_record": "private marker"}), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid Snapshot") as exc:
        prepare(source, tmp_path / "review")
    assert "private marker" not in str(exc.value)
    assert not (tmp_path / "review").exists()

async def test_captured_baseline_uses_same_gather_and_strips_metadata(monkeypatch, isolated_settings):
    from wideseek.eval.capture import Question, collect
    from wideseek.models import SearchHit
    from wideseek.retrieval.orchestrator import Orchestrator

    isolated_settings.index_on_search = False
    async def gather(self, providers, pq, limit, pageno=1):
        return {"engine": [SearchHit(url="https://example.org/entry", title="reference entry",
                                     snippet="reference entry", text="reference entry", extra={"internal": "hidden"}),
                           SearchHit(url="https://example.net/entry", title="other", snippet="other")]}

    monkeypatch.setattr(Orchestrator, "_gather", gather)
    [row] = await collect([Question(query="reference entry", include_domains=["example.org"])], top_k=1)
    assert row.include_domains == ["example.org"]
    assert row.sources["engine@round1"] == [Page(url="https://example.org/entry", title="reference entry", evidence="reference entry")]
    assert [p.url for p in row.runs["wideseek"]] == ["https://example.org/entry"]
    assert "internal" not in row.model_dump_json() and "hidden" not in row.model_dump_json()


def test_capture_process_uses_disposable_store(tmp_path, monkeypatch):
    import os
    import sys
    from unittest.mock import patch

    from wideseek import config
    from wideseek.eval import capture

    questions = tmp_path / "questions.jsonl"
    output = tmp_path / "snapshot.jsonl"
    questions.write_text('{"query":"first question"}\n', encoding="utf-8")
    probe = {}
    async def fake_collect(rows, top_k):
        settings = config.get_settings()
        probe["directory"] = settings.data_dir
        assert settings.cache_dir.parent == settings.qdrant_path.parent == settings.data_dir
        assert settings.data_dir != tmp_path and settings.qdrant_url is None
        assert not settings.index_on_search and not settings.llm_configured and settings.oidc_client_secret is None
        assert config.Settings.model_config["env_file"] is None
        return [capture.Snapshot(query=rows[0].query, sources={}, runs={"wideseek": []})]

    monkeypatch.setattr(config, "_settings", None)
    monkeypatch.setattr(capture, "collect", fake_collect)
    monkeypatch.setattr(capture.logging, "disable", lambda *_: None)
    monkeypatch.setattr(sys, "argv", ["capture", str(questions), str(output)])
    with patch.dict(os.environ, {"WIDESEEK_QDRANT_URL": "https://example.org/store", "WIDESEEK_DATA_DIR": str(tmp_path),
                                 "OIDC_CLIENT_SECRET": "synthetic"}):
        capture.main()
    assert not probe["directory"].exists()
    assert json.loads(output.read_bytes()) == {"query": "first question", "sources": {}, "runs": {"wideseek": []}}
