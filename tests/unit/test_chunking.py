"""Tests for ragdemo.chunking.chunk_document."""

from ragdemo.chunking import chunk_document


def test_chunk_document_returns_single_chunk_when_text_shorter_than_size():
    chunks = chunk_document("one two three", chunk_size_tokens=10, overlap_tokens=2)

    assert chunks == ["one two three"]


def test_chunk_document_splits_into_multiple_chunks_with_overlap():
    words = [f"w{i}" for i in range(10)]
    text = " ".join(words)

    chunks = chunk_document(text, chunk_size_tokens=4, overlap_tokens=1)

    assert chunks == ["w0 w1 w2 w3", "w3 w4 w5 w6", "w6 w7 w8 w9"]


def test_chunk_document_empty_text_returns_no_chunks():
    assert chunk_document("", chunk_size_tokens=400, overlap_tokens=50) == []
