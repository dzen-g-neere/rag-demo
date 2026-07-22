"""Embeds text via the configured Ollama embedding model (proposal.md §3).

nomic-embed-text is trained with asymmetric task prefixes; omitting them
measurably hurts retrieval quality, so callers must say whether they're
embedding a document or a query.
"""

from typing import Literal

from ragdemo.ollama_client import embed as ollama_embed

_PREFIXES = {
    "search_document": "search_document: ",
    "search_query": "search_query: ",
}


def embed_texts(
    texts: list[str],
    model: str,
    task: Literal["search_document", "search_query"] = "search_document",
) -> list[list[float]]:
    """Return one embedding vector per input text, prefixed for the given task."""
    prefix = _PREFIXES[task]
    return ollama_embed([prefix + text for text in texts], model)
