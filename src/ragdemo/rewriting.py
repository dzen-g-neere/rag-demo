"""Agentic query rewriting for ambiguous queries (proposal.md Stage 3)."""

from typing import Protocol


class QueryRewriter(Protocol):
    """Anything that can turn a query into a clarified/decomposed one."""

    def rewrite(self, query: str) -> str: ...


class LLMQueryRewriter:
    """Query rewriter backed by the generation LLM via Ollama.

    Not yet implemented — see `ChromaRetriever` docstring.
    """

    def rewrite(self, query: str) -> str:
        raise NotImplementedError(
            "LLMQueryRewriter.rewrite: pipeline logic not yet implemented"
        )
