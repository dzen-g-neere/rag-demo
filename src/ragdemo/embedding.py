"""Embeds text via the configured Ollama embedding model (proposal.md §3)."""


def embed_texts(texts: list[str], model: str) -> list[list[float]]:
    """Return one embedding vector per input text.

    Not yet implemented — see `ragdemo.corpus` docstring.
    """
    raise NotImplementedError("embed_texts: embedding logic not yet implemented")
