"""Cross-encoder reranking of retrieval candidates (proposal.md Stage 2)."""

from typing import Protocol

from ragdemo.retrieval import Chunk


class Reranker(Protocol):
    """Anything that can rescore and truncate a candidate list."""

    def rerank(self, query: str, candidates: list[Chunk], k: int) -> list[Chunk]: ...


class CrossEncoderReranker:
    """Reranker backed by a sentence-transformers cross-encoder model.

    Not yet implemented — see `ChromaRetriever` docstring.
    """

    def rerank(self, query: str, candidates: list[Chunk], k: int) -> list[Chunk]:
        raise NotImplementedError(
            "CrossEncoderReranker.rerank: pipeline logic not yet implemented"
        )
