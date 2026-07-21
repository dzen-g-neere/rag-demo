"""Tests for ragdemo.cli (stage classes and build_index faked — no real
Chroma/Ollama; see tests/integration for the real end-to-end flow)."""

import pandas as pd
from click.testing import CliRunner

from ragdemo.cli import main
from ragdemo.config import Settings
from ragdemo.retrieval import Chunk


class FakeRetriever:
    def retrieve(self, query, k):
        return [Chunk(id="lisp-0", text="Lisp had GC.", score=1.0)]


class FakeReranker:
    def rerank(self, query, candidates, k):
        return candidates[:k]


class FakeRewriter:
    def rewrite(self, query, previous_attempt=None):
        return f"rewritten: {query}"


class FakeGenerator:
    def generate(self, query, context):
        return f"answer for: {query}"


def _patch_stage_classes(monkeypatch):
    monkeypatch.setattr("ragdemo.cli.ChromaRetriever", FakeRetriever)
    monkeypatch.setattr("ragdemo.cli.CrossEncoderReranker", FakeReranker)
    monkeypatch.setattr("ragdemo.cli.LLMQueryRewriter", FakeRewriter)
    monkeypatch.setattr("ragdemo.cli.OllamaGenerator", FakeGenerator)


def test_cli_help_lists_eval_and_index_commands():
    result = CliRunner().invoke(main, ["--help"])
    assert result.exit_code == 0
    assert "eval" in result.output
    assert "index" in result.output
    assert "chunks" in result.output
    assert "query" in result.output
    assert "fetch" in result.output


def test_cli_fetch_writes_articles_and_reports_count(tmp_path, monkeypatch):
    corpus_dir = tmp_path / "corpus"
    monkeypatch.setattr("ragdemo.cli.settings", Settings(corpus_dir=corpus_dir))

    captured = {}

    def fake_fetch(topics, output_dir):
        captured["topics"] = topics
        captured["output_dir"] = output_dir
        return [output_dir / f"{t.lower()}.md" for t in topics]

    monkeypatch.setattr("ragdemo.cli.fetch_wikipedia_corpus", fake_fetch)

    result = CliRunner().invoke(main, ["fetch", "Haskell", "Elixir"])

    assert result.exit_code == 0, result.output
    assert captured["topics"] == ["Haskell", "Elixir"]
    assert captured["output_dir"] == corpus_dir
    assert "Fetched 2 of 2 requested article(s)" in result.output


def test_cli_fetch_reports_when_some_topics_are_skipped(tmp_path, monkeypatch):
    corpus_dir = tmp_path / "corpus"
    monkeypatch.setattr("ragdemo.cli.settings", Settings(corpus_dir=corpus_dir))

    def fake_fetch(topics, output_dir):
        return [output_dir / "haskell.md"]

    monkeypatch.setattr("ragdemo.cli.fetch_wikipedia_corpus", fake_fetch)

    result = CliRunner().invoke(main, ["fetch", "Haskell", "Not A Real Topic XYZ"])

    assert result.exit_code == 0, result.output
    assert "Fetched 1 of 2 requested article(s)" in result.output


def test_cli_chunks_prints_id_and_text_for_each_chunk(tmp_path, monkeypatch):
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "README.md").write_text("not corpus content", encoding="utf-8")
    (corpus_dir / "lisp.md").write_text(
        "Lisp introduced garbage collection. " * 5, encoding="utf-8"
    )

    monkeypatch.setattr(
        "ragdemo.cli.settings",
        Settings(corpus_dir=corpus_dir, chunk_size_tokens=5, chunk_overlap_tokens=1),
    )

    result = CliRunner().invoke(main, ["chunks"])

    assert result.exit_code == 0, result.output
    assert "=== lisp-0 ===" in result.output
    assert "Lisp introduced garbage collection." in result.output


def test_cli_chunks_reports_error_when_corpus_empty(tmp_path, monkeypatch):
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    monkeypatch.setattr("ragdemo.cli.settings", Settings(corpus_dir=empty_dir))

    result = CliRunner().invoke(main, ["chunks"])

    assert result.exit_code != 0
    assert "No corpus documents found" in result.output


def test_cli_index_reports_chunk_and_document_count(tmp_path, monkeypatch):
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "README.md").write_text("not corpus content", encoding="utf-8")
    (corpus_dir / "lisp.md").write_text(
        "Lisp introduced garbage collection. " * 5, encoding="utf-8"
    )

    monkeypatch.setattr(
        "ragdemo.cli.settings",
        Settings(corpus_dir=corpus_dir, chunk_size_tokens=5, chunk_overlap_tokens=1),
    )
    captured = {}

    def fake_build_index(chunk_ids, chunk_texts, persist_dir):
        captured["chunk_ids"] = chunk_ids
        captured["chunk_texts"] = chunk_texts

    monkeypatch.setattr("ragdemo.cli.build_index", fake_build_index)

    result = CliRunner().invoke(main, ["index"])

    assert result.exit_code == 0, result.output
    assert "Indexed" in result.output
    assert captured["chunk_texts"]
    assert all(cid.startswith("lisp-") for cid in captured["chunk_ids"])


def test_cli_index_reports_error_when_corpus_empty(tmp_path, monkeypatch):
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    monkeypatch.setattr("ragdemo.cli.settings", Settings(corpus_dir=empty_dir))

    result = CliRunner().invoke(main, ["index"])

    assert result.exit_code != 0
    assert "No corpus documents found" in result.output


def test_cli_eval_writes_comparison_and_per_query_csvs(tmp_path, monkeypatch):
    queries_path = tmp_path / "queries.yaml"
    queries_path.write_text(
        'queries:\n'
        '  - id: q01\n'
        '    text: "which language first had GC?"\n'
        "    ambiguous: true\n"
        '    ground_truth_chunk_ids: ["lisp-0"]\n',
        encoding="utf-8",
    )
    results_dir = tmp_path / "results"
    monkeypatch.setattr(
        "ragdemo.cli.settings", Settings(queries_path=queries_path, results_dir=results_dir)
    )

    _patch_stage_classes(monkeypatch)

    result = CliRunner().invoke(main, ["eval"])

    assert result.exit_code == 0, result.output
    assert (results_dir / "per_query_log.csv").exists()
    assert (results_dir / "comparison.csv").exists()
    assert (results_dir / "ambiguous_accuracy.png").exists()

    assert "Running 1 query × 3 stages..." in result.output
    assert "[1/1] q01: which language first had GC?" in result.output
    assert "stage1_naive... done (" in result.output
    assert "stage2_rerank... done (" in result.output
    assert "stage3_agentic... done (" in result.output
    assert "All queries done in " in result.output

    per_query = pd.read_csv(results_dir / "per_query_log.csv")
    assert len(per_query) == 3
    assert set(per_query["stage"]) == {"stage1_naive", "stage2_rerank", "stage3_agentic"}
    assert (per_query["recall_at_k"] == 1.0).all()

    assert "rewrite_latency_ms" in per_query.columns
    non_stage3 = per_query[per_query["stage"] != "stage3_agentic"]
    assert (non_stage3["rewrite_latency_ms"] == 0.0).all()

    assert "retry_attempted" in per_query.columns
    assert not per_query["retry_attempted"].any()

    assert "first_rewritten_query" in per_query.columns
    stage3_row = per_query[per_query["stage"] == "stage3_agentic"].iloc[0]
    assert stage3_row["first_rewritten_query"] == stage3_row["rewritten_query"]

    comparison = pd.read_csv(results_dir / "comparison.csv")
    assert "rewrite_latency_ms" in comparison.columns
    assert "retry_attempted" in comparison.columns


def test_cli_eval_reports_error_when_no_query_file(tmp_path, monkeypatch):
    monkeypatch.setattr("ragdemo.cli.settings", Settings(queries_path=tmp_path / "missing.yaml"))

    result = CliRunner().invoke(main, ["eval"])

    assert result.exit_code != 0
    assert "No query file found" in result.output


def test_cli_query_runs_all_three_stages_by_default(monkeypatch):
    _patch_stage_classes(monkeypatch)

    result = CliRunner().invoke(main, ["query", "which language first had GC?"])

    assert result.exit_code == 0, result.output
    assert "stage1_naive" in result.output
    assert "stage2_rerank" in result.output
    assert "stage3_agentic" in result.output
    assert result.output.count("Answer:") == 3


def test_cli_query_restricts_to_one_named_stage(monkeypatch):
    _patch_stage_classes(monkeypatch)

    result = CliRunner().invoke(
        main, ["query", "which language first had GC?", "--stage", "stage1"]
    )

    assert result.exit_code == 0, result.output
    assert "stage1_naive" in result.output
    assert "stage2_rerank" not in result.output
    assert "stage3_agentic" not in result.output
    assert result.output.count("Answer:") == 1


def test_cli_query_accepts_multiple_stage_flags(monkeypatch):
    _patch_stage_classes(monkeypatch)

    result = CliRunner().invoke(
        main,
        ["query", "which language first had GC?", "--stage", "stage1", "--stage", "stage3"],
    )

    assert result.exit_code == 0, result.output
    assert "stage1_naive" in result.output
    assert "stage2_rerank" not in result.output
    assert "stage3_agentic" in result.output
    assert result.output.count("Answer:") == 2


def test_cli_query_stats_flag_prints_extra_detail(monkeypatch):
    _patch_stage_classes(monkeypatch)

    result = CliRunner().invoke(
        main,
        ["query", "which language first had GC?", "--stage", "stage1", "--stats"],
    )

    assert result.exit_code == 0, result.output
    assert "Retrieved chunks: lisp-0" in result.output
    assert "Retrieval latency:" in result.output
    assert "Generation latency:" in result.output
    assert "LLM calls: 1" in result.output


def test_cli_query_stats_flag_shows_rewritten_query_for_stage3(monkeypatch):
    _patch_stage_classes(monkeypatch)

    result = CliRunner().invoke(
        main,
        ["query", "which language first had GC?", "--stage", "stage3", "--stats"],
    )

    assert result.exit_code == 0, result.output
    assert "Rewritten query: rewritten: which language first had GC?" in result.output
    assert "Rewrite latency:" in result.output
    assert "Retried after insufficient context: False" in result.output


def test_cli_query_stats_shows_retry_when_first_answer_is_insufficient(monkeypatch):
    class InsufficientThenGoodGenerator:
        def __init__(self):
            self.calls = 0

        def generate(self, query, context):
            self.calls += 1
            if self.calls == 1:
                return "INSUFFICIENT CONTEXT: nothing relevant found"
            return f"answer for: {query}"

    class DistinctRewriter:
        def rewrite(self, query, previous_attempt=None):
            if previous_attempt is None:
                return f"first attempt: {query}"
            return f"retry attempt: {query}"

    monkeypatch.setattr("ragdemo.cli.ChromaRetriever", FakeRetriever)
    monkeypatch.setattr("ragdemo.cli.CrossEncoderReranker", FakeReranker)
    monkeypatch.setattr("ragdemo.cli.LLMQueryRewriter", DistinctRewriter)
    monkeypatch.setattr("ragdemo.cli.OllamaGenerator", InsufficientThenGoodGenerator)

    result = CliRunner().invoke(
        main, ["query", "which language first had GC?", "--stage", "stage3", "--stats"]
    )

    assert result.exit_code == 0, result.output
    assert "Retried after insufficient context: True" in result.output
    assert "LLM calls: 4" in result.output
    assert "First rewrite attempt: first attempt: which language first had GC?" in result.output
    assert (
        "Rewritten query (after retry): retry attempt: which language first had GC?"
        in result.output
    )
    assert not result.output.split("Answer:")[1].split("\n")[0].strip().startswith(
        "INSUFFICIENT CONTEXT:"
    )


def test_cli_query_without_stats_omits_extra_detail(monkeypatch):
    _patch_stage_classes(monkeypatch)

    result = CliRunner().invoke(main, ["query", "which language first had GC?"])

    assert result.exit_code == 0, result.output
    assert "Retrieved chunks:" not in result.output
    assert "LLM calls:" not in result.output
