"""Splits corpus documents into ~300-500 token chunks (proposal.md §2.1)."""


def chunk_document(text: str, chunk_size_tokens: int, overlap_tokens: int) -> list[str]:
    """Split text into overlapping chunks of chunk_size_tokens words each.

    Uses whitespace word count as the token-size unit (an approximation —
    good enough at this corpus's scale, see design doc) and doesn't try to
    respect sentence boundaries; overlap mitigates context loss at a cut.
    """
    words = text.split()
    if not words:
        return []
    step = chunk_size_tokens - overlap_tokens
    chunks = []
    start = 0
    while start < len(words):
        chunks.append(" ".join(words[start : start + chunk_size_tokens]))
        if start + chunk_size_tokens >= len(words):
            break
        start += step
    return chunks
