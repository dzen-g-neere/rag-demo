"""Naive top-k retrieval over the persisted vector store (proposal.md
Stage 1). Defines the Retriever interface every stage composes against."""

from dataclasses import dataclass
from typing import Protocol


@dataclass
class Chunk:
    """A retrieved corpus chunk with its similarity/rerank score."""

    id: str
    text: str
    score: float


class Retriever(Protocol):
    """Anything that can turn a query into ranked chunks."""

    def retrieve(self, query: str, k: int) -> list[Chunk]: ...


class ChromaRetriever:
    """Retriever backed by a persisted ChromaDB collection.

    Not yet implemented — wiring up the real Ollama embedding call and
    ChromaDB query is pipeline-algorithm work, tracked separately from
    this structural scaffolding.
    """

    def retrieve(self, query: str, k: int) -> list[Chunk]:
        raise NotImplementedError(
            "ChromaRetriever.retrieve: pipeline logic not yet implemented"
        )
