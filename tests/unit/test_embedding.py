"""Tests for ragdemo.embedding.embed_texts (ollama_client.embed faked)."""

from ragdemo.embedding import embed_texts


def test_embed_texts_prefixes_documents_by_default(monkeypatch):
    captured = {}

    def fake_ollama_embed(texts, model):
        captured["texts"] = texts
        captured["model"] = model
        return [[0.0, 0.0, 0.0] for _ in texts]

    monkeypatch.setattr("ragdemo.embedding.ollama_embed", fake_ollama_embed)

    result = embed_texts(["hello", "world"], "nomic-embed-text")

    assert captured["texts"] == ["search_document: hello", "search_document: world"]
    assert captured["model"] == "nomic-embed-text"
    assert result == [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]


def test_embed_texts_prefixes_queries_when_task_is_search_query(monkeypatch):
    captured = {}

    def fake_ollama_embed(texts, model):
        captured["texts"] = texts
        return [[1.0]]

    monkeypatch.setattr("ragdemo.embedding.ollama_embed", fake_ollama_embed)

    embed_texts(["what is lisp"], "nomic-embed-text", task="search_query")

    assert captured["texts"] == ["search_query: what is lisp"]
