"""Cross-encoder reranking of retrieval candidates (proposal.md Stage 2)."""

from typing import Protocol

from ragdemo.config import settings
from ragdemo.retrieval import Chunk


class Reranker(Protocol):
    """Anything that can rescore and truncate a candidate list."""

    def rerank(self, query: str, candidates: list[Chunk], k: int) -> list[Chunk]: ...


class CrossEncoderReranker:
    """Reranker backed by a sentence-transformers cross-encoder model.

    Loads the model lazily on first use (or accepts one directly, for
    tests) since constructing a real CrossEncoder downloads/loads weights.
    """

    def __init__(self, model=None):
        self._model = model

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(settings.reranker_model)
        return self._model

    def rerank(self, query: str, candidates: list[Chunk], k: int) -> list[Chunk]:
        model = self._get_model()
        pairs = [(query, c.text) for c in candidates]
        scores = model.predict(pairs)
        ranked = sorted(zip(candidates, scores), key=lambda pair: pair[1], reverse=True)
        return [Chunk(id=c.id, text=c.text, score=float(score)) for c, score in ranked[:k]]
