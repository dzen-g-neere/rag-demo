"""Integration test: real sentence-transformers CrossEncoder (network for
model download, no Ollama)."""

import pytest

from ragdemo.reranking import CrossEncoderReranker
from ragdemo.retrieval import Chunk


@pytest.mark.integration
def test_rerank_with_real_cross_encoder_model():
    candidates = [
        Chunk(id="a", text="Fortran is a scientific computing language.", score=0.0),
        Chunk(id="b", text="Lisp introduced garbage collection in 1959.", score=0.0),
    ]

    result = CrossEncoderReranker().rerank(
        "Which language introduced garbage collection?", candidates, k=1
    )

    assert result[0].id == "b"
