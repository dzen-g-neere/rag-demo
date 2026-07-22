"""Tests for ragdemo.generation.OllamaGenerator (ollama_client.chat faked)."""

from ragdemo.config import settings
from ragdemo.generation import INSUFFICIENT_CONTEXT_MARKER, OllamaGenerator
from ragdemo.retrieval import Chunk


def test_generate_returns_stripped_model_response_and_includes_context(monkeypatch):
    captured = {}

    def fake_chat(prompt, model):
        captured["prompt"] = prompt
        captured["model"] = model
        return "  Lisp introduced garbage collection in 1959.  "

    monkeypatch.setattr("ragdemo.generation.ollama_chat", fake_chat)

    context = [Chunk(id="lisp-0", text="Lisp introduced garbage collection.", score=1.0)]
    result = OllamaGenerator().generate("Which language had GC first?", context)

    assert result == "Lisp introduced garbage collection in 1959."
    assert "[lisp-0] Lisp introduced garbage collection." in captured["prompt"]
    assert "Which language had GC first?" in captured["prompt"]
    assert captured["model"] == settings.generation_model


def test_generation_prompt_specifies_exact_insufficient_context_marker(monkeypatch):
    captured = {}

    def fake_chat(prompt, model):
        captured["prompt"] = prompt
        return "some answer"

    monkeypatch.setattr("ragdemo.generation.ollama_chat", fake_chat)

    context = [Chunk(id="a", text="text", score=1.0)]
    OllamaGenerator().generate("query", context)

    assert INSUFFICIENT_CONTEXT_MARKER in captured["prompt"]
