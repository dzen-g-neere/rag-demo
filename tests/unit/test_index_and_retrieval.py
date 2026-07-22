"""Tests for ragdemo.index and ragdemo.retrieval, sharing a populated
ChromaDB fixture since retrieval only makes sense against a built index.
embed_texts is faked with deterministic vectors — no real Ollama calls."""

import chromadb
import pytest

from ragdemo.config import Settings
from ragdemo.config import settings
from ragdemo.index import build_index
from ragdemo.retrieval import ChromaRetriever

# Deterministic embeddings for exactly the texts these tests use, so
# nearest-neighbor results are predictable without a real embedding model.
_VECTORS = {
    "Lisp introduced garbage collection.": [1.0, 0.0],
    "Fortran was designed for scientific computing.": [0.0, 1.0],
    "garbage collection history": [1.0, 0.0],
    "scientific computing origins": [0.0, 1.0],
}


def _fake_embed_texts(texts, model, task="search_document"):
    return [_VECTORS[text] for text in texts]


@pytest.fixture
def populated_index(tmp_path, monkeypatch):
    monkeypatch.setattr("ragdemo.index.embed_texts", _fake_embed_texts)
    persist_dir = tmp_path / "chroma"
    build_index(
        chunk_ids=["lisp-0", "fortran-0"],
        chunk_texts=[
            "Lisp introduced garbage collection.",
            "Fortran was designed for scientific computing.",
        ],
        persist_dir=persist_dir,
    )
    return persist_dir


def test_build_index_persists_queryable_collection(populated_index):
    client = chromadb.PersistentClient(path=str(populated_index))
    collection = client.get_collection(settings.chroma_collection_name)

    assert collection.count() == 2


def test_build_index_is_idempotent_on_rebuild(populated_index, monkeypatch):
    monkeypatch.setattr("ragdemo.index.embed_texts", _fake_embed_texts)

    build_index(
        chunk_ids=["lisp-0", "fortran-0"],
        chunk_texts=[
            "Lisp introduced garbage collection.",
            "Fortran was designed for scientific computing.",
        ],
        persist_dir=populated_index,
    )

    client = chromadb.PersistentClient(path=str(populated_index))
    collection = client.get_collection(settings.chroma_collection_name)
    assert collection.count() == 2


def test_chroma_retriever_returns_nearest_chunk_first(populated_index, monkeypatch):
    monkeypatch.setattr("ragdemo.retrieval.embed_texts", _fake_embed_texts)
    monkeypatch.setattr("ragdemo.retrieval.settings", Settings(chroma_dir=populated_index))

    result = ChromaRetriever().retrieve("garbage collection history", k=1)

    assert len(result) == 1
    assert result[0].id == "lisp-0"
    assert result[0].text == "Lisp introduced garbage collection."
    assert result[0].score == pytest.approx(1.0, abs=1e-4)


def test_chroma_retriever_raises_clear_error_when_index_missing(tmp_path, monkeypatch):
    monkeypatch.setattr("ragdemo.retrieval.settings", Settings(chroma_dir=tmp_path / "no-index"))

    with pytest.raises(RuntimeError, match="ragdemo index"):
        ChromaRetriever().retrieve("anything", k=1)
