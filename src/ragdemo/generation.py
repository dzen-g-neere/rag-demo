"""Final answer generation from a query and its supporting chunks."""

from typing import Protocol

from ragdemo.config import settings
from ragdemo.ollama_client import chat as ollama_chat
from ragdemo.retrieval import Chunk

INSUFFICIENT_CONTEXT_MARKER = "INSUFFICIENT CONTEXT:"

_GENERATION_PROMPT = """Answer the question using ONLY the information in the context below. If the
context does not contain enough information to answer, respond with EXACTLY
the phrase "INSUFFICIENT CONTEXT:" followed by a brief note on what's
missing — do not guess. Otherwise, answer normally without that phrase.

Context:
{context_block}

Question: {query}

Answer:"""


class Generator(Protocol):
    """Anything that can turn a query + context chunks into an answer."""

    def generate(self, query: str, context: list[Chunk]) -> str: ...


class OllamaGenerator:
    """Generator backed by an Ollama-served LLM."""

    def generate(self, query: str, context: list[Chunk]) -> str:
        context_block = "\n\n".join(f"[{c.id}] {c.text}" for c in context)
        prompt = _GENERATION_PROMPT.format(context_block=context_block, query=query)
        return ollama_chat(prompt, settings.generation_model).strip()
