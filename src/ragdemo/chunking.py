"""Splits corpus documents into ~300-500 token chunks (proposal.md §2.1)."""


def chunk_document(text: str, chunk_size_tokens: int, overlap_tokens: int) -> list[str]:
    """Split text into overlapping token-sized chunks.

    Not yet implemented — see `ragdemo.corpus` docstring.
    """
    raise NotImplementedError("chunk_document: chunking logic not yet implemented")
