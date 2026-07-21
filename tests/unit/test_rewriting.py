"""Tests for ragdemo.rewriting.LLMQueryRewriter (ollama_client.chat faked)."""

from ragdemo.config import settings
from ragdemo.rewriting import LLMQueryRewriter


def test_rewrite_returns_stripped_model_response(monkeypatch):
    captured = {}

    def fake_chat(prompt, model):
        captured["prompt"] = prompt
        captured["model"] = model
        return '  "which language first implemented garbage collection"  \n'

    monkeypatch.setattr("ragdemo.rewriting.ollama_chat", fake_chat)

    result = LLMQueryRewriter().rewrite("which language did GC first?")

    assert result == "which language first implemented garbage collection"
    assert "which language did GC first?" in captured["prompt"]
    assert captured["model"] == settings.generation_model


def test_rewrite_without_previous_attempt_uses_first_time_prompt(monkeypatch):
    captured = {}

    def fake_chat(prompt, model):
        captured["prompt"] = prompt
        return "rewritten query"

    monkeypatch.setattr("ragdemo.rewriting.ollama_chat", fake_chat)

    LLMQueryRewriter().rewrite("original query")

    assert "original query" in captured["prompt"]
    assert "Previous rewrite" not in captured["prompt"]


def test_rewrite_with_previous_attempt_asks_for_a_different_angle(monkeypatch):
    captured = {}

    def fake_chat(prompt, model):
        captured["prompt"] = prompt
        return "a genuinely different rewritten query"

    monkeypatch.setattr("ragdemo.rewriting.ollama_chat", fake_chat)

    result = LLMQueryRewriter().rewrite(
        "original query", previous_attempt="first rewritten query"
    )

    assert result == "a genuinely different rewritten query"
    assert "original query" in captured["prompt"]
    assert "first rewritten query" in captured["prompt"]
