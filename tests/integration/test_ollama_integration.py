"""Integration tests against a real local Ollama server. Requires Ollama
running with the configured models pulled:
`ollama pull nomic-embed-text`, `ollama pull llama3.1:8b`."""

import pytest

from ragdemo.config import settings
from ragdemo.embedding import embed_texts
from ragdemo.generation import OllamaGenerator
from ragdemo.retrieval import Chunk
from ragdemo.rewriting import LLMQueryRewriter


@pytest.mark.integration
def test_embed_texts_returns_real_embedding_vector():
    vectors = embed_texts(["Lisp introduced garbage collection."], settings.embedding_model)

    assert len(vectors) == 1
    assert len(vectors[0]) > 0


@pytest.mark.integration
def test_generate_answers_from_real_ollama_model():
    context = [Chunk(id="lisp-0", text="Lisp introduced garbage collection in 1959.", score=1.0)]

    answer = OllamaGenerator().generate("When did Lisp introduce garbage collection?", context)

    assert "1959" in answer


@pytest.mark.integration
def test_rewrite_returns_nonempty_string_from_real_ollama_model():
    rewritten = LLMQueryRewriter().rewrite("first GC language?")

    assert isinstance(rewritten, str)
    assert len(rewritten) > 0
