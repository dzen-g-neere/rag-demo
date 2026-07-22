"""Tests for ragdemo.ollama_client (fake ollama.Client — no real server)."""

import ollama
import pytest

from ragdemo.ollama_client import OllamaUnavailableError, chat, embed


class FakeEmbedResponse:
    def __init__(self, embeddings):
        self.embeddings = embeddings


class FakeMessage:
    def __init__(self, content):
        self.content = content


class FakeChatResponse:
    def __init__(self, content):
        self.message = FakeMessage(content)


class FakeClient:
    def __init__(self, embed_result=None, chat_result=None, raise_exc=None):
        self._embed_result = embed_result
        self._chat_result = chat_result
        self._raise_exc = raise_exc
        self.last_chat_kwargs = None

    def embed(self, model, input):
        if self._raise_exc:
            raise self._raise_exc
        return self._embed_result

    def chat(self, model, messages, think=None):
        self.last_chat_kwargs = {"model": model, "messages": messages, "think": think}
        if self._raise_exc:
            raise self._raise_exc
        return self._chat_result


def test_embed_returns_embeddings_from_client():
    fake = FakeClient(embed_result=FakeEmbedResponse([[0.1, 0.2]]))

    result = embed(["hello"], "nomic-embed-text", client=fake)

    assert result == [[0.1, 0.2]]


def test_embed_raises_ollama_unavailable_on_response_error():
    fake = FakeClient(raise_exc=ollama.ResponseError("model not found", 404))

    with pytest.raises(OllamaUnavailableError, match="not available"):
        embed(["hello"], "missing-model", client=fake)


def test_embed_raises_ollama_unavailable_on_connection_error():
    fake = FakeClient(raise_exc=ConnectionError("Connection refused"))

    with pytest.raises(OllamaUnavailableError, match="Could not reach"):
        embed(["hello"], "nomic-embed-text", client=fake)


def test_chat_returns_message_content_from_client():
    fake = FakeClient(chat_result=FakeChatResponse("hi there"))

    result = chat("hello", "qwen3.5:9b-q4_K_M", client=fake)

    assert result == "hi there"


def test_chat_raises_ollama_unavailable_on_response_error():
    fake = FakeClient(raise_exc=ollama.ResponseError("model not found", 404))

    with pytest.raises(OllamaUnavailableError, match="not available"):
        chat("hello", "missing-model", client=fake)


def test_chat_raises_ollama_unavailable_on_connection_error():
    fake = FakeClient(raise_exc=ConnectionError("Connection refused"))

    with pytest.raises(OllamaUnavailableError, match="Could not reach"):
        chat("hello", "qwen3.5:9b-q4_K_M", client=fake)


def test_chat_requests_low_thinking_effort():
    fake = FakeClient(chat_result=FakeChatResponse("hi there"))

    chat("hello", "qwen3.5:9b-q4_K_M", client=fake)

    assert fake.last_chat_kwargs["think"] == "low"


class ThinkingUnsupportedThenSuccessClient:
    """Simulates a model that rejects think=..., then succeeds without it —
    the real behavior of non-reasoning models like Llama 3.1 in Ollama."""

    def __init__(self, chat_result):
        self._chat_result = chat_result
        self.calls: list[dict] = []

    def chat(self, model, messages, think=None):
        self.calls.append({"model": model, "messages": messages, "think": think})
        if think is not None:
            raise ollama.ResponseError(f'"{model}" does not support thinking', 400)
        return self._chat_result


def test_chat_falls_back_to_no_thinking_when_model_does_not_support_it():
    fake = ThinkingUnsupportedThenSuccessClient(chat_result=FakeChatResponse("hi there"))

    result = chat("hello", "llama3.1:8b", client=fake)

    assert result == "hi there"
    assert len(fake.calls) == 2
    assert fake.calls[0]["think"] == "low"
    assert fake.calls[1]["think"] is None
