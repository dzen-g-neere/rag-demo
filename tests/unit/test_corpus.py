"""Tests for ragdemo.corpus.fetch_wikipedia_corpus (wikipedia.page faked —
no real network calls here; see tests/integration for the real fetch)."""

import pytest
import wikipedia

from ragdemo.corpus import fetch_wikipedia_corpus


class FakePage:
    def __init__(self, title, content, url):
        self.title = title
        self.content = content
        self.url = url


def test_fetch_wikipedia_corpus_writes_one_markdown_file_per_topic(tmp_path, monkeypatch):
    def fake_page(title, auto_suggest=False):
        return FakePage(
            title=title,
            content=f"Content about {title}.",
            url=f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}",
        )

    monkeypatch.setattr("ragdemo.corpus.wikipedia.page", fake_page)
    output_dir = tmp_path / "corpus"

    result = fetch_wikipedia_corpus(["Lisp (programming language)"], output_dir)

    assert len(result) == 1
    assert result[0].name == "lisp-programming-language.md"
    written = result[0].read_text(encoding="utf-8")
    assert written.startswith("Content about Lisp (programming language).")
    assert "https://en.wikipedia.org/wiki/Lisp_(programming_language)" in written
    assert "CC BY-SA 4.0" in written
    assert "creativecommons.org/licenses/by-sa/4.0" in written


def test_fetch_wikipedia_corpus_skips_topic_on_disambiguation_error(tmp_path, monkeypatch):
    def fake_page(title, auto_suggest=False):
        if title == "Python":
            raise wikipedia.exceptions.DisambiguationError(
                "Python", ["Python (programming language)", "Python (snake)"]
            )
        return FakePage(
            title=title,
            content=f"Content about {title}.",
            url=f"https://en.wikipedia.org/wiki/{title}",
        )

    monkeypatch.setattr("ragdemo.corpus.wikipedia.page", fake_page)
    output_dir = tmp_path / "corpus"

    with pytest.warns(UserWarning, match="Skipping 'Python'"):
        result = fetch_wikipedia_corpus(["Python", "Lisp"], output_dir)

    assert len(result) == 1
    assert result[0].name == "lisp.md"
