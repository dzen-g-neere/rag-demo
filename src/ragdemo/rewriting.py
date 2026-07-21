"""Agentic query rewriting for ambiguous queries (proposal.md Stage 3)."""

from typing import Protocol

from ragdemo.config import settings
from ragdemo.ollama_client import chat as ollama_chat

_REWRITE_PROMPT = """You are a search query clarifier for a knowledge base about the history of
programming languages. The user's query may be ambiguous or under-specified
for a similarity search. Rewrite it as a single, clearer, more specific
search query that would retrieve the most relevant passages. Do not answer
the query — output only the rewritten query text, with no explanation,
preamble, or quotation marks.

Original query: {query}

Rewritten query:"""

_RETRY_REWRITE_PROMPT = """You are a search query clarifier for a knowledge base about the history of
programming languages. You already rewrote this query once, but the search
it produced found insufficient information to answer it. Rewrite the
ORIGINAL query again, from a genuinely different angle than your previous
attempt — different keywords, different framing — since repeating the same
search is unlikely to find anything new. Output only the rewritten query
text, with no explanation, preamble, or quotation marks.

Original query: {query}
Previous rewrite that found insufficient information: {previous_attempt}

New rewritten query:"""


class QueryRewriter(Protocol):
    """Anything that can turn a query into a clarified/decomposed one."""

    def rewrite(self, query: str, previous_attempt: str | None = None) -> str: ...


class LLMQueryRewriter:
    """Query rewriter backed by the generation LLM via Ollama."""

    def rewrite(self, query: str, previous_attempt: str | None = None) -> str:
        if previous_attempt is None:
            prompt = _REWRITE_PROMPT.format(query=query)
        else:
            prompt = _RETRY_REWRITE_PROMPT.format(query=query, previous_attempt=previous_attempt)
        return ollama_chat(prompt, settings.generation_model).strip().strip('"')
