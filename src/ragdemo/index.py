"""Builds and persists the ChromaDB collection used by ragdemo.retrieval."""

from pathlib import Path


def build_index(chunk_ids: list[str], chunk_texts: list[str], persist_dir: Path) -> None:
    """Embed and persist chunks into a ChromaDB collection at persist_dir.

    Not yet implemented — see `ragdemo.corpus` docstring.
    """
    raise NotImplementedError("build_index: indexing logic not yet implemented")
