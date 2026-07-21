"""Integration test: real ragdemo index + ChromaRetriever end-to-end on a
tiny fixture corpus. Requires Ollama running with nomic-embed-text pulled."""

import pytest

from ragdemo.config import Settings
from ragdemo.index import build_index
from ragdemo.retrieval import ChromaRetriever


@pytest.mark.integration
def test_index_and_retrieve_real_embeddings(tmp_path, monkeypatch):
    chroma_dir = tmp_path / "chroma"
    build_index(
        chunk_ids=["lisp-0", "fortran-0"],
        chunk_texts=[
            "Lisp introduced garbage collection in 1959.",
            "Fortran was designed for scientific computing in the 1950s.",
        ],
        persist_dir=chroma_dir,
    )
    monkeypatch.setattr("ragdemo.retrieval.settings", Settings(chroma_dir=chroma_dir))

    result = ChromaRetriever().retrieve("garbage collection history", k=1)

    assert result[0].id == "lisp-0"
