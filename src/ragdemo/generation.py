"""Final answer generation from a query and its supporting chunks."""

from typing import Protocol

from ragdemo.retrieval import Chunk


class Generator(Protocol):
    """Anything that can turn a query + context chunks into an answer."""

    def generate(self, query: str, context: list[Chunk]) -> str: ...


class OllamaGenerator:
    """Generator backed by an Ollama-served LLM.

    Not yet implemented — see `ChromaRetriever` docstring.
    """

    def generate(self, query: str, context: list[Chunk]) -> str:
        raise NotImplementedError(
            "OllamaGenerator.generate: pipeline logic not yet implemented"
        )
