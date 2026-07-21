"""Naive top-k retrieval over the persisted vector store (proposal.md
Stage 1). Defines the Retriever interface every stage composes against."""

import chromadb
from chromadb.errors import NotFoundError
from dataclasses import dataclass
from typing import Protocol

from ragdemo.config import settings
from ragdemo.embedding import embed_texts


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
    """Retriever backed by a persisted ChromaDB collection."""

    def retrieve(self, query: str, k: int) -> list[Chunk]:
        client = chromadb.PersistentClient(path=str(settings.chroma_dir))
        try:
            collection = client.get_collection(settings.chroma_collection_name)
        except NotFoundError as exc:
            raise RuntimeError(
                f"No index found at {settings.chroma_dir}. Run `ragdemo index` first."
            ) from exc
        query_embedding = embed_texts([query], settings.embedding_model, task="search_query")[0]
        results = collection.query(query_embeddings=[query_embedding], n_results=k)
        return [
            Chunk(id=chunk_id, text=text, score=1.0 - distance)
            for chunk_id, text, distance in zip(
                results["ids"][0], results["documents"][0], results["distances"][0]
            )
        ]
