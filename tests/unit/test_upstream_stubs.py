from pathlib import Path

import pytest

from ragdemo.chunking import chunk_document
from ragdemo.corpus import fetch_wikipedia_corpus
from ragdemo.embedding import embed_texts
from ragdemo.index import build_index


def test_fetch_wikipedia_corpus_not_yet_implemented():
    with pytest.raises(NotImplementedError):
        fetch_wikipedia_corpus(["Lisp"], Path("corpus"))


def test_chunk_document_not_yet_implemented():
    with pytest.raises(NotImplementedError):
        chunk_document("some text", chunk_size_tokens=400, overlap_tokens=50)


def test_embed_texts_not_yet_implemented():
    with pytest.raises(NotImplementedError):
        embed_texts(["some text"], model="nomic-embed-text")


def test_build_index_not_yet_implemented():
    with pytest.raises(NotImplementedError):
        build_index(["c0"], ["some text"], Path("data/chroma"))
