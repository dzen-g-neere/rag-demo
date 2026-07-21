"""Tests for ragdemo.reranking.CrossEncoderReranker (fake model — no real
sentence-transformers download; see tests/integration for the real model)."""

from ragdemo.reranking import CrossEncoderReranker
from ragdemo.retrieval import Chunk


class FakeCrossEncoderModel:
    """Stub with the one CrossEncoder method reranking.py calls."""

    def __init__(self, scores):
        self._scores = scores

    def predict(self, pairs):
        return self._scores


def test_rerank_sorts_by_score_descending_and_truncates_to_k():
    candidates = [
        Chunk(id="a", text="text a", score=0.5),
        Chunk(id="b", text="text b", score=0.9),
        Chunk(id="c", text="text c", score=0.1),
    ]
    reranker = CrossEncoderReranker(model=FakeCrossEncoderModel(scores=[0.2, 0.8, 0.6]))

    result = reranker.rerank("query", candidates, k=2)

    assert [c.id for c in result] == ["b", "c"]
    assert result[0].score == 0.8
    assert result[1].score == 0.6


def test_rerank_calls_model_with_query_candidate_pairs():
    captured = {}

    class RecordingModel:
        def predict(self, pairs):
            captured["pairs"] = pairs
            return [0.0] * len(pairs)

    candidates = [Chunk(id="a", text="text a", score=0.0)]
    CrossEncoderReranker(model=RecordingModel()).rerank("my query", candidates, k=1)

    assert captured["pairs"] == [("my query", "text a")]
