"""Integration test: real Wikipedia fetch (network only, no Ollama)."""

import pytest

from ragdemo.corpus import fetch_wikipedia_corpus


@pytest.mark.integration
def test_fetch_wikipedia_corpus_writes_real_lisp_article(tmp_path):
    output_dir = tmp_path / "corpus"

    result = fetch_wikipedia_corpus(["Lisp (programming language)"], output_dir)

    assert len(result) == 1
    content = result[0].read_text(encoding="utf-8")
    assert len(content) > 500
    assert "lisp" in content.lower()
