"""Thin wrapper around the Ollama SDK — the only module that talks to
Ollama directly, so embedding/generation/rewriting stay swappable."""

import httpx
import ollama


class OllamaUnavailableError(RuntimeError):
    """Ollama is unreachable, or the requested model hasn't been pulled."""


def embed(
    texts: list[str], model: str, client: "ollama.Client | None" = None
) -> list[list[float]]:
    """Embed a batch of texts with the given Ollama model."""
    client = client or ollama.Client()
    try:
        response = client.embed(model=model, input=texts)
    except ollama.ResponseError as exc:
        raise OllamaUnavailableError(
            f"Ollama model '{model}' not available ({exc.error}). Run `ollama pull {model}`."
        ) from exc
    except (ConnectionError, httpx.HTTPError) as exc:
        raise OllamaUnavailableError(
            f"Could not reach Ollama server: {exc}. Is `ollama serve` running?"
        ) from exc
    return response.embeddings


def _chat_no_thinking(client: "ollama.Client", model: str, messages: list[dict]) -> "ollama.ChatResponse":
    """One chat call with no thinking parameter, errors translated to OllamaUnavailableError."""
    try:
        return client.chat(model=model, messages=messages)
    except ollama.ResponseError as exc:
        raise OllamaUnavailableError(
            f"Ollama model '{model}' not available ({exc.error}). Run `ollama pull {model}`."
        ) from exc
    except (ConnectionError, httpx.HTTPError) as exc:
        raise OllamaUnavailableError(
            f"Could not reach Ollama server: {exc}. Is `ollama serve` running?"
        ) from exc


def chat(prompt: str, model: str, client: "ollama.Client | None" = None) -> str:
    """Send a single user-turn prompt to the given Ollama model, return its reply text.

    Requests low thinking effort for models that support it: reasoning-capable
    models can otherwise spend hundreds of tokens deliberating before
    answering even trivial prompts (observed: ~1489 tokens to rewrite an
    8-word query). Falls back to no thinking parameter for models that don't
    support it at all (e.g. Llama 3.1) rather than treating that as fatal.
    """
    client = client or ollama.Client()
    messages = [{"role": "user", "content": prompt}]
    try:
        response = client.chat(model=model, messages=messages, think="low")
    except ollama.ResponseError as exc:
        if "does not support thinking" not in exc.error:
            raise OllamaUnavailableError(
                f"Ollama model '{model}' not available ({exc.error}). Run `ollama pull {model}`."
            ) from exc
        response = _chat_no_thinking(client, model, messages)
    except (ConnectionError, httpx.HTTPError) as exc:
        raise OllamaUnavailableError(
            f"Could not reach Ollama server: {exc}. Is `ollama serve` running?"
        ) from exc
    return response.message.content
