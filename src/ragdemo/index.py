"""Builds and persists the ChromaDB collection used by ragdemo.retrieval."""

from pathlib import Path

import chromadb
from chromadb.errors import NotFoundError

from ragdemo.config import settings
from ragdemo.embedding import embed_texts


def build_index(chunk_ids: list[str], chunk_texts: list[str], persist_dir: Path) -> None:
    """Embed and persist chunks into a fresh ChromaDB collection at persist_dir.

    Always rebuilds from scratch: an existing collection with the same name
    is dropped first, so this is a clean, reproducible rebuild from corpus/,
    not an incremental upsert.
    """
    client = chromadb.PersistentClient(path=str(persist_dir))
    try:
        client.delete_collection(settings.chroma_collection_name)
    except NotFoundError:
        pass
    collection = client.create_collection(
        settings.chroma_collection_name,
        embedding_function=None,
        metadata={"hnsw:space": "cosine"},
    )
    embeddings = embed_texts(chunk_texts, settings.embedding_model, task="search_document")
    collection.add(ids=chunk_ids, embeddings=embeddings, documents=chunk_texts)
