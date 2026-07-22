
# Pipeline Algorithms Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace every `NotImplementedError` stub in `src/ragdemo/` with a real implementation — corpus fetch, chunking, embedding, indexing, retrieval, reranking, query rewriting, generation — and wire `cli.py`'s `eval` command (plus a new `index` command) so the full pipeline is runnable end-to-end against a real, locally-running Ollama server.

**Architecture:** A new `ollama_client.py` is the single place that talks to the Ollama SDK; `embedding.py`, `rewriting.py`, and `generation.py` become thin adapters over it. `index.py`/`retrieval.py` share the same `embedding.embed_texts` call (with a `task` prefix parameter) so query and document embeddings never drift out of sync. `pipeline.py`, `metrics.py`, and `config.py`'s existing fields are unchanged — this plan only adds two new `Settings` fields.

**Tech Stack:** Python 3.11+, uv, ChromaDB (cosine space), sentence-transformers `CrossEncoder`, Ollama (Python client, real local server), `wikipedia` (new dependency), click, pandas, matplotlib, pytest.

## Global Constraints

- **Never `git commit` or open a pull request.** Every task below ends with `git add` only — leave changes staged for the user to review and commit themselves (per `CLAUDE.md`).
- **Single Ollama boundary**: only `ollama_client.py` imports/uses the `ollama` SDK directly. No retry/backoff logic anywhere — a failed call surfaces immediately via `OllamaUnavailableError` (a `RuntimeError` subclass) with an actionable message.
- **`embed_texts(texts, model, task="search_document")`**: `task` is `Literal["search_document", "search_query"]`; `nomic-embed-text` requires this prefix for correct retrieval quality. Documents always use `"search_document"`, queries always use `"search_query"`.
- **`Settings` additions are additive only**: `chroma_collection_name: str = "ragdemo_chunks"` and `queries_path: Path` (→ `eval/queries.yaml`). No existing field changes.
- **Chunking unit is whitespace words**, not a real tokenizer — approximation is acceptable at this corpus's scale (per design doc).
- **ChromaDB collection is a clean rebuild every time** `build_index` runs (delete-then-recreate), configured for cosine space; retrieval score is `1 - distance` so higher-is-better holds from retrieval through reranking.
- **Faithfulness and accuracy-on-ambiguous-subset are never auto-computed.** Both are blank columns in `results/per_query_log.csv` for manual grading — no LLM-judge. The automatically-generated `results/ambiguous_accuracy.png` charts **retrieval recall@k on the ambiguous subset**, explicitly labeled as a retrieval-hit-rate proxy, never as judged "answer accuracy."
- **Docstrings 1-3 lines**, longer only where the *why* isn't obvious (existing project convention — literal code in this plan follows it; don't add more).
- **New dependency**: `wikipedia` (added via `uv add wikipedia`, not hand-edited).
- **Test reorganization**: `tests/unit/test_upstream_stubs.py` and `tests/unit/test_stage_stubs.py` are deleted (each covered 4 unrelated modules that are no longer interchangeable one-line stubs) and replaced by one test file per module. `tests/integration/` tests are real (not faked) and marked `@pytest.mark.integration`; add `addopts = "-m 'not integration'"` to `pyproject.toml` so plain `pytest` excludes them by default (per the structural design doc: "run manually rather than on every save").
- **This sandbox has no Ollama.** Tasks that need a real Ollama server (embedding/chat calls) are written and left for the user to run via `pytest -m integration` on their own machine. Tasks needing only network access (Wikipedia fetch, sentence-transformers model download) ARE run and verified in this sandbox.

---

### Task 1: Config additions (`chroma_collection_name`, `queries_path`)

**Files:**
- Modify: `src/ragdemo/config.py`
- Modify: `tests/unit/test_config.py`

**Interfaces:**
- Consumes: nothing new.
- Produces: `settings.chroma_collection_name: str` and `settings.queries_path: Path` — consumed by `index.py`/`retrieval.py` (Tasks 6-7) and `cli.py` (Tasks 11-12).

- [ ] **Step 1: Write the failing test**

Modify `tests/unit/test_config.py` to:

```python
from ragdemo.config import Settings, settings


def test_default_settings_have_expected_retrieval_params():
    assert settings.retrieval_k == 5
    assert settings.rerank_candidate_k == 20


def test_default_settings_have_expected_chroma_collection_name():
    assert settings.chroma_collection_name == "ragdemo_chunks"


def test_settings_paths_are_absolute():
    s = Settings()
    assert s.corpus_dir.is_absolute()
    assert s.chroma_dir.is_absolute()
    assert s.results_dir.is_absolute()
    assert s.queries_path.is_absolute()
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest tests/unit/test_config.py -v
```

Expected: FAIL — `test_default_settings_have_expected_chroma_collection_name` and `test_settings_paths_are_absolute` fail with `AttributeError: 'Settings' object has no attribute 'chroma_collection_name'` (or `'queries_path'`).

- [ ] **Step 3: Write the implementation**

Modify `src/ragdemo/config.py` — add two fields after `results_dir` and extend the docstring's `Attributes:` list to match:

```python
"""Central configuration for the ragdemo pipeline: model names, retrieval
parameters, and filesystem paths, shared by the CLI and the notebooks."""

from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    """Tunable pipeline settings.

    Attributes:
        embedding_model: Ollama model name used to embed chunks and queries.
        reranker_model: sentence-transformers cross-encoder model name.
        generation_model: Ollama model name used for answer generation and
            query rewriting.
        chunk_size_tokens: Target chunk size, in tokens, for corpus splitting.
        chunk_overlap_tokens: Token overlap between adjacent chunks.
        retrieval_k: Chunks returned by naive retrieval (stage 1) and the
            final count passed to generation after reranking.
        rerank_candidate_k: Candidates over-fetched before reranking
            (stage 2 and 3).
        corpus_dir: Directory containing the committed source documents.
        chroma_dir: Directory where the persisted vector store lives.
        results_dir: Directory where eval-harness output is written.
        chroma_collection_name: Name of the ChromaDB collection built by
            `ragdemo.index.build_index` and queried by `ChromaRetriever`.
        queries_path: Path to the fixed query set consumed by `ragdemo eval`.
    """

    embedding_model: str = "nomic-embed-text"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    generation_model: str = "qwen3.5:9b-q4_K_M"
    chunk_size_tokens: int = 400
    chunk_overlap_tokens: int = 50
    retrieval_k: int = 5
    rerank_candidate_k: int = 20
    corpus_dir: Path = field(default_factory=lambda: REPO_ROOT / "corpus")
    chroma_dir: Path = field(default_factory=lambda: REPO_ROOT / "data" / "chroma")
    results_dir: Path = field(default_factory=lambda: REPO_ROOT / "results")
    chroma_collection_name: str = "ragdemo_chunks"
    queries_path: Path = field(default_factory=lambda: REPO_ROOT / "eval" / "queries.yaml")


settings = Settings()
```

- [ ] **Step 4: Run test to verify it passes**

```bash
uv run pytest tests/unit/test_config.py -v
```

Expected: 4 passed.

- [ ] **Step 5: Stage for review**

```bash
git add src/ragdemo/config.py tests/unit/test_config.py
```

---

### Task 2: `chunking.py` — real `chunk_document`

**Files:**
- Modify: `src/ragdemo/chunking.py`
- Create: `tests/unit/test_chunking.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `chunk_document(text: str, chunk_size_tokens: int, overlap_tokens: int) -> list[str]` — consumed by `cli.py`'s `index` command (Task 11).

- [ ] **Step 1: Write the failing test**

Create `tests/unit/test_chunking.py`:

```python
"""Tests for ragdemo.chunking.chunk_document."""

from ragdemo.chunking import chunk_document


def test_chunk_document_returns_single_chunk_when_text_shorter_than_size():
    chunks = chunk_document("one two three", chunk_size_tokens=10, overlap_tokens=2)

    assert chunks == ["one two three"]


def test_chunk_document_splits_into_multiple_chunks_with_overlap():
    words = [f"w{i}" for i in range(10)]
    text = " ".join(words)

    chunks = chunk_document(text, chunk_size_tokens=4, overlap_tokens=1)

    assert chunks == ["w0 w1 w2 w3", "w3 w4 w5 w6", "w6 w7 w8 w9"]


def test_chunk_document_empty_text_returns_no_chunks():
    assert chunk_document("", chunk_size_tokens=400, overlap_tokens=50) == []
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest tests/unit/test_chunking.py -v
```

Expected: FAIL — all three tests raise `NotImplementedError: chunk_document: chunking logic not yet implemented`.

- [ ] **Step 3: Write the implementation**

Replace `src/ragdemo/chunking.py`:

```python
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
```

- [ ] **Step 4: Run test to verify it passes**

```bash
uv run pytest tests/unit/test_chunking.py -v
```

Expected: 3 passed.

- [ ] **Step 5: Stage for review**

```bash
git add src/ragdemo/chunking.py tests/unit/test_chunking.py
```

---

### Task 3: `corpus.py` — real `fetch_wikipedia_corpus`

**Files:**
- Modify: `src/ragdemo/corpus.py`
- Create: `tests/unit/test_corpus.py`
- Modify: `pyproject.toml` (new `wikipedia` dependency, via `uv add`)

**Interfaces:**
- Consumes: nothing.
- Produces: `fetch_wikipedia_corpus(topics: list[str], output_dir: Path) -> list[Path]` — not consumed elsewhere in this plan (it's a manually-invoked acquisition step, per the design doc's "code only, not run" scope).

- [ ] **Step 1: Add the `wikipedia` dependency**

```bash
uv add wikipedia
```

Expected: output includes `Added wikipedia==<version>`; `pyproject.toml`'s `dependencies` list now includes a `"wikipedia>=..."` entry and `uv.lock` is updated.

- [ ] **Step 2: Write the failing test**

Create `tests/unit/test_corpus.py`:

```python
"""Tests for ragdemo.corpus.fetch_wikipedia_corpus (wikipedia.page faked —
no real network calls here; see tests/integration for the real fetch)."""

import pytest
import wikipedia

from ragdemo.corpus import fetch_wikipedia_corpus


class FakePage:
    def __init__(self, title, content):
        self.title = title
        self.content = content


def test_fetch_wikipedia_corpus_writes_one_markdown_file_per_topic(tmp_path, monkeypatch):
    def fake_page(title, auto_suggest=False):
        return FakePage(title=title, content=f"Content about {title}.")

    monkeypatch.setattr("ragdemo.corpus.wikipedia.page", fake_page)
    output_dir = tmp_path / "corpus"

    result = fetch_wikipedia_corpus(["Lisp (programming language)"], output_dir)

    assert len(result) == 1
    assert result[0].name == "lisp-programming-language.md"
    assert result[0].read_text(encoding="utf-8") == "Content about Lisp (programming language)."


def test_fetch_wikipedia_corpus_skips_topic_on_disambiguation_error(tmp_path, monkeypatch):
    def fake_page(title, auto_suggest=False):
        if title == "Python":
            raise wikipedia.exceptions.DisambiguationError(
                "Python", ["Python (programming language)", "Python (snake)"]
            )
        return FakePage(title=title, content=f"Content about {title}.")

    monkeypatch.setattr("ragdemo.corpus.wikipedia.page", fake_page)
    output_dir = tmp_path / "corpus"

    with pytest.warns(UserWarning, match="Skipping 'Python'"):
        result = fetch_wikipedia_corpus(["Python", "Lisp"], output_dir)

    assert len(result) == 1
    assert result[0].name == "lisp.md"
```

- [ ] **Step 3: Run test to verify it fails**

```bash
uv run pytest tests/unit/test_corpus.py -v
```

Expected: FAIL — both tests raise `NotImplementedError: fetch_wikipedia_corpus: acquisition logic not yet implemented`.

- [ ] **Step 4: Write the implementation**

Replace `src/ragdemo/corpus.py`:

```python
"""Corpus acquisition and cleaning (proposal.md §2.2): pulls Wikipedia
articles into corpus/ as versioned Markdown files."""

import re
import warnings
from pathlib import Path

import wikipedia


def _slugify(title: str) -> str:
    """Turn a Wikipedia page title into a filesystem-safe, lowercase slug."""
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


def fetch_wikipedia_corpus(topics: list[str], output_dir: Path) -> list[Path]:
    """Fetch each topic's Wikipedia article and save it as Markdown.

    Topics that fail to resolve (disambiguation, not found) are skipped
    with a warning rather than aborting the whole batch.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for topic in topics:
        try:
            page = wikipedia.page(topic, auto_suggest=False)
        except (wikipedia.exceptions.DisambiguationError, wikipedia.exceptions.PageError) as exc:
            warnings.warn(f"Skipping '{topic}': {exc}")
            continue
        path = output_dir / f"{_slugify(page.title)}.md"
        path.write_text(page.content, encoding="utf-8")
        written.append(path)
    return written
```

- [ ] **Step 5: Run test to verify it passes**

```bash
uv run pytest tests/unit/test_corpus.py -v
```

Expected: 2 passed.

- [ ] **Step 6: Stage for review**

```bash
git add pyproject.toml uv.lock src/ragdemo/corpus.py tests/unit/test_corpus.py
```

---

### Task 4: `ollama_client.py` — new shared Ollama wrapper

**Files:**
- Create: `src/ragdemo/ollama_client.py`
- Create: `tests/unit/test_ollama_client.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `embed(texts: list[str], model: str, client=None) -> list[list[float]]`, `chat(prompt: str, model: str, client=None) -> str`, and `OllamaUnavailableError(RuntimeError)` — consumed by `embedding.py` (Task 5), `rewriting.py` (Task 9), `generation.py` (Task 10), and `cli.py` (Tasks 11-12).

- [ ] **Step 1: Write the failing test**

Create `tests/unit/test_ollama_client.py`:

```python
"""Tests for ragdemo.ollama_client (fake ollama.Client — no real server)."""

import httpx
import ollama
import pytest

from ragdemo.ollama_client import OllamaUnavailableError, chat, embed


class FakeEmbedResponse:
    def __init__(self, embeddings):
        self.embeddings = embeddings


class FakeMessage:
    def __init__(self, content):
        self.content = content


class FakeChatResponse:
    def __init__(self, content):
        self.message = FakeMessage(content)


class FakeClient:
    def __init__(self, embed_result=None, chat_result=None, raise_exc=None):
        self._embed_result = embed_result
        self._chat_result = chat_result
        self._raise_exc = raise_exc

    def embed(self, model, input):
        if self._raise_exc:
            raise self._raise_exc
        return self._embed_result

    def chat(self, model, messages):
        if self._raise_exc:
            raise self._raise_exc
        return self._chat_result


def test_embed_returns_embeddings_from_client():
    fake = FakeClient(embed_result=FakeEmbedResponse([[0.1, 0.2]]))

    result = embed(["hello"], "nomic-embed-text", client=fake)

    assert result == [[0.1, 0.2]]


def test_embed_raises_ollama_unavailable_on_response_error():
    fake = FakeClient(raise_exc=ollama.ResponseError("model not found", 404))

    with pytest.raises(OllamaUnavailableError, match="not available"):
        embed(["hello"], "missing-model", client=fake)


def test_embed_raises_ollama_unavailable_on_connection_error():
    fake = FakeClient(raise_exc=httpx.ConnectError("refused"))

    with pytest.raises(OllamaUnavailableError, match="Could not reach"):
        embed(["hello"], "nomic-embed-text", client=fake)


def test_chat_returns_message_content_from_client():
    fake = FakeClient(chat_result=FakeChatResponse("hi there"))

    result = chat("hello", "qwen3.5:9b-q4_K_M", client=fake)

    assert result == "hi there"


def test_chat_raises_ollama_unavailable_on_response_error():
    fake = FakeClient(raise_exc=ollama.ResponseError("model not found", 404))

    with pytest.raises(OllamaUnavailableError, match="not available"):
        chat("hello", "missing-model", client=fake)
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest tests/unit/test_ollama_client.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'ragdemo.ollama_client'`.

- [ ] **Step 3: Write the implementation**

Create `src/ragdemo/ollama_client.py`:

```python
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
    except httpx.HTTPError as exc:
        raise OllamaUnavailableError(
            f"Could not reach Ollama server: {exc}. Is `ollama serve` running?"
        ) from exc
    return response.embeddings


def chat(prompt: str, model: str, client: "ollama.Client | None" = None) -> str:
    """Send a single user-turn prompt to the given Ollama model, return its reply text."""
    client = client or ollama.Client()
    try:
        response = client.chat(model=model, messages=[{"role": "user", "content": prompt}])
    except ollama.ResponseError as exc:
        raise OllamaUnavailableError(
            f"Ollama model '{model}' not available ({exc.error}). Run `ollama pull {model}`."
        ) from exc
    except httpx.HTTPError as exc:
        raise OllamaUnavailableError(
            f"Could not reach Ollama server: {exc}. Is `ollama serve` running?"
        ) from exc
    return response.message.content
```

- [ ] **Step 4: Run test to verify it passes**

```bash
uv run pytest tests/unit/test_ollama_client.py -v
```

Expected: 5 passed.

- [ ] **Step 5: Stage for review**

```bash
git add src/ragdemo/ollama_client.py tests/unit/test_ollama_client.py
```

---

### Task 5: `embedding.py` — real `embed_texts` with task prefixing

**Files:**
- Modify: `src/ragdemo/embedding.py`
- Create: `tests/unit/test_embedding.py`

**Interfaces:**
- Consumes: `ollama_client.embed(texts, model, client=None)` (Task 4).
- Produces: `embed_texts(texts: list[str], model: str, task: Literal["search_document", "search_query"] = "search_document") -> list[list[float]]` — consumed by `index.py` (Task 6) and `retrieval.py` (Task 7).

- [ ] **Step 1: Write the failing test**

Create `tests/unit/test_embedding.py`:

```python
"""Tests for ragdemo.embedding.embed_texts (ollama_client.embed faked)."""

from ragdemo.embedding import embed_texts


def test_embed_texts_prefixes_documents_by_default(monkeypatch):
    captured = {}

    def fake_ollama_embed(texts, model):
        captured["texts"] = texts
        captured["model"] = model
        return [[0.0, 0.0, 0.0] for _ in texts]

    monkeypatch.setattr("ragdemo.embedding.ollama_embed", fake_ollama_embed)

    result = embed_texts(["hello", "world"], "nomic-embed-text")

    assert captured["texts"] == ["search_document: hello", "search_document: world"]
    assert captured["model"] == "nomic-embed-text"
    assert result == [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]


def test_embed_texts_prefixes_queries_when_task_is_search_query(monkeypatch):
    captured = {}

    def fake_ollama_embed(texts, model):
        captured["texts"] = texts
        return [[1.0]]

    monkeypatch.setattr("ragdemo.embedding.ollama_embed", fake_ollama_embed)

    embed_texts(["what is lisp"], "nomic-embed-text", task="search_query")

    assert captured["texts"] == ["search_query: what is lisp"]
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest tests/unit/test_embedding.py -v
```

Expected: FAIL — both tests raise `NotImplementedError: embed_texts: embedding logic not yet implemented`.

- [ ] **Step 3: Write the implementation**

Replace `src/ragdemo/embedding.py`:

```python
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
```

- [ ] **Step 4: Run test to verify it passes**

```bash
uv run pytest tests/unit/test_embedding.py -v
```

Expected: 2 passed.

- [ ] **Step 5: Stage for review**

```bash
git add src/ragdemo/embedding.py tests/unit/test_embedding.py
```

---

### Task 6: `index.py` — real `build_index`

**Files:**
- Modify: `src/ragdemo/index.py`
- Create: `tests/unit/test_index_and_retrieval.py`
- Delete: `tests/unit/test_upstream_stubs.py` (all 4 modules it covered — corpus, chunking, embedding, index — now have their own real test files)

**Interfaces:**
- Consumes: `embed_texts(texts, model, task=...)` (Task 5), `settings.chroma_collection_name`/`settings.embedding_model` (Task 1 / existing).
- Produces: `build_index(chunk_ids: list[str], chunk_texts: list[str], persist_dir: Path) -> None` — consumed by `retrieval.py`'s tests (Task 7) and `cli.py`'s `index` command (Task 11).

- [ ] **Step 1: Delete the obsolete combined stub test file**

```bash
git rm tests/unit/test_upstream_stubs.py
```

- [ ] **Step 2: Write the failing test**

Create `tests/unit/test_index_and_retrieval.py`:

```python
"""Tests for ragdemo.index and ragdemo.retrieval, sharing a populated
ChromaDB fixture since retrieval only makes sense against a built index.
embed_texts is faked with deterministic vectors — no real Ollama calls."""

import chromadb
import pytest

from ragdemo.config import settings
from ragdemo.index import build_index

# Deterministic embeddings for exactly the texts these tests use, so
# nearest-neighbor results are predictable without a real embedding model.
_VECTORS = {
    "Lisp introduced garbage collection.": [1.0, 0.0],
    "Fortran was designed for scientific computing.": [0.0, 1.0],
    "garbage collection history": [1.0, 0.0],
    "scientific computing origins": [0.0, 1.0],
}


def _fake_embed_texts(texts, model, task="search_document"):
    return [_VECTORS[text] for text in texts]


@pytest.fixture
def populated_index(tmp_path, monkeypatch):
    monkeypatch.setattr("ragdemo.index.embed_texts", _fake_embed_texts)
    persist_dir = tmp_path / "chroma"
    build_index(
        chunk_ids=["lisp-0", "fortran-0"],
        chunk_texts=[
            "Lisp introduced garbage collection.",
            "Fortran was designed for scientific computing.",
        ],
        persist_dir=persist_dir,
    )
    return persist_dir


def test_build_index_persists_queryable_collection(populated_index):
    client = chromadb.PersistentClient(path=str(populated_index))
    collection = client.get_collection(settings.chroma_collection_name)

    assert collection.count() == 2


def test_build_index_is_idempotent_on_rebuild(populated_index, monkeypatch):
    monkeypatch.setattr("ragdemo.index.embed_texts", _fake_embed_texts)

    build_index(
        chunk_ids=["lisp-0", "fortran-0"],
        chunk_texts=[
            "Lisp introduced garbage collection.",
            "Fortran was designed for scientific computing.",
        ],
        persist_dir=populated_index,
    )

    client = chromadb.PersistentClient(path=str(populated_index))
    collection = client.get_collection(settings.chroma_collection_name)
    assert collection.count() == 2
```

- [ ] **Step 3: Run test to verify it fails**

```bash
uv run pytest tests/unit/test_index_and_retrieval.py -v
```

Expected: FAIL — both tests raise `NotImplementedError: build_index: indexing logic not yet implemented`.

- [ ] **Step 4: Write the implementation**

Replace `src/ragdemo/index.py`:

```python
"""Builds and persists the ChromaDB collection used by ragdemo.retrieval."""

from pathlib import Path

import chromadb
from chromadb.errors import NotFoundError

from ragdemo.config import settings
from ragdemo.embedding import embed_texts


def build_index(chunk_ids: list[str], chunk_texts: list[str], persist_dir: Path) -> None:
    """Embed and persist chunks into a fresh ChromaDB collection at persist_dir.

    Always rebuilds from scratch: an existing collection with the same name
    is dropped first, so this is a clean, reproducible rebuild from corpus/,
    not an incremental upsert.
    """
    client = chromadb.PersistentClient(path=str(persist_dir))
    try:
        client.delete_collection(settings.chroma_collection_name)
    except NotFoundError:
        pass
    collection = client.create_collection(
        settings.chroma_collection_name,
        embedding_function=None,
        metadata={"hnsw:space": "cosine"},
    )
    embeddings = embed_texts(chunk_texts, settings.embedding_model, task="search_document")
    collection.add(ids=chunk_ids, embeddings=embeddings, documents=chunk_texts)
```

- [ ] **Step 5: Run test to verify it passes**

```bash
uv run pytest tests/unit/test_index_and_retrieval.py -v
```

Expected: 2 passed.

- [ ] **Step 6: Stage for review**

```bash
git add src/ragdemo/index.py tests/unit/test_index_and_retrieval.py
git add tests/unit/test_upstream_stubs.py
```

(The second `git add` stages the deletion recorded by `git rm` in Step 1.)

---

### Task 7: `retrieval.py` — real `ChromaRetriever`

**Files:**
- Modify: `src/ragdemo/retrieval.py:23-34` (only the `ChromaRetriever` class body — `Chunk` and `Retriever` are unchanged)
- Modify: `tests/unit/test_index_and_retrieval.py` (append retrieval tests)
- Delete: `tests/unit/test_stage_stubs.py` (all 4 modules it covered — retrieval, reranking, rewriting, generation — now have their own real test files, starting with this task)

**Interfaces:**
- Consumes: `embed_texts(texts, model, task=...)` (Task 5), `settings.chroma_dir`/`settings.chroma_collection_name` (existing/Task 1).
- Produces: `ChromaRetriever.retrieve(query: str, k: int) -> list[Chunk]` (unchanged signature) — consumed by `pipeline.py` (existing, unchanged) and `cli.py`'s `eval` command (Task 12).

- [ ] **Step 1: Delete the obsolete combined stub test file**

```bash
git rm tests/unit/test_stage_stubs.py
```

- [ ] **Step 2: Write the failing test**

Append to `tests/unit/test_index_and_retrieval.py` (add these imports to the top alongside the existing ones, and these two test functions at the end of the file):

```python
from ragdemo.config import Settings
from ragdemo.retrieval import Chunk, ChromaRetriever
```

```python
def test_chroma_retriever_returns_nearest_chunk_first(populated_index, monkeypatch):
    monkeypatch.setattr("ragdemo.retrieval.embed_texts", _fake_embed_texts)
    monkeypatch.setattr("ragdemo.retrieval.settings", Settings(chroma_dir=populated_index))

    result = ChromaRetriever().retrieve("garbage collection history", k=1)

    assert len(result) == 1
    assert result[0].id == "lisp-0"
    assert result[0].text == "Lisp introduced garbage collection."
    assert result[0].score == pytest.approx(1.0, abs=1e-4)


def test_chroma_retriever_raises_clear_error_when_index_missing(tmp_path, monkeypatch):
    monkeypatch.setattr("ragdemo.retrieval.settings", Settings(chroma_dir=tmp_path / "no-index"))

    with pytest.raises(RuntimeError, match="ragdemo index"):
        ChromaRetriever().retrieve("anything", k=1)
```

- [ ] **Step 3: Run test to verify it fails**

```bash
uv run pytest tests/unit/test_index_and_retrieval.py -v
```

Expected: FAIL — the two new tests raise `NotImplementedError: ChromaRetriever.retrieve: pipeline logic not yet implemented`.

- [ ] **Step 4: Write the implementation**

In `src/ragdemo/retrieval.py`, keep the `Chunk` dataclass and `Retriever` Protocol exactly as they are (lines 1-20); replace only the `ChromaRetriever` class (lines 23-34) with:

```python
class ChromaRetriever:
    """Retriever backed by a persisted ChromaDB collection."""

    def retrieve(self, query: str, k: int) -> list[Chunk]:
        client = chromadb.PersistentClient(path=str(settings.chroma_dir))
        try:
            collection = client.get_collection(settings.chroma_collection_name)
        except NotFoundError as exc:
            raise RuntimeError(
                f"No index found at {settings.chroma_dir}. Run `ragdemo index` first."
            ) from exc
        query_embedding = embed_texts([query], settings.embedding_model, task="search_query")[0]
        results = collection.query(query_embeddings=[query_embedding], n_results=k)
        return [
            Chunk(id=chunk_id, text=text, score=1.0 - distance)
            for chunk_id, text, distance in zip(
                results["ids"][0], results["documents"][0], results["distances"][0]
            )
        ]
```

Add these imports at the top of `src/ragdemo/retrieval.py` (alongside the existing `from dataclasses import dataclass` / `from typing import Protocol`):

```python
import chromadb
from chromadb.errors import NotFoundError

from ragdemo.config import settings
from ragdemo.embedding import embed_texts
```

- [ ] **Step 5: Run test to verify it passes**

```bash
uv run pytest tests/unit/test_index_and_retrieval.py -v
```

Expected: 4 passed.

- [ ] **Step 6: Stage for review**

```bash
git add src/ragdemo/retrieval.py tests/unit/test_index_and_retrieval.py
git add tests/unit/test_stage_stubs.py
```

(The second `git add` stages the deletion recorded by `git rm` in Step 1.)

---

### Task 8: `reranking.py` — real `CrossEncoderReranker`

**Files:**
- Modify: `src/ragdemo/reranking.py:14-23` (only the `CrossEncoderReranker` class body — `Reranker` Protocol is unchanged)
- Create: `tests/unit/test_reranking.py`

**Interfaces:**
- Consumes: `settings.reranker_model` (existing), `sentence_transformers.CrossEncoder` (new — imported lazily).
- Produces: `CrossEncoderReranker(model=None)`, `.rerank(query: str, candidates: list[Chunk], k: int) -> list[Chunk]` (unchanged call signature, added optional constructor param) — consumed by `pipeline.py` (existing, unchanged) and `cli.py`'s `eval` command (Task 12).

- [ ] **Step 1: Write the failing test**

Create `tests/unit/test_reranking.py`:

```python
"""Tests for ragdemo.reranking.CrossEncoderReranker (fake model — no real
sentence-transformers download; see tests/integration for the real model)."""

from ragdemo.reranking import CrossEncoderReranker
from ragdemo.retrieval import Chunk


class FakeCrossEncoderModel:
    """Stub with the one CrossEncoder method reranking.py calls."""

    def __init__(self, scores):
        self._scores = scores

    def predict(self, pairs):
        return self._scores


def test_rerank_sorts_by_score_descending_and_truncates_to_k():
    candidates = [
        Chunk(id="a", text="text a", score=0.5),
        Chunk(id="b", text="text b", score=0.9),
        Chunk(id="c", text="text c", score=0.1),
    ]
    reranker = CrossEncoderReranker(model=FakeCrossEncoderModel(scores=[0.2, 0.8, 0.6]))

    result = reranker.rerank("query", candidates, k=2)

    assert [c.id for c in result] == ["b", "c"]
    assert result[0].score == 0.8
    assert result[1].score == 0.6


def test_rerank_calls_model_with_query_candidate_pairs():
    captured = {}

    class RecordingModel:
        def predict(self, pairs):
            captured["pairs"] = pairs
            return [0.0] * len(pairs)

    candidates = [Chunk(id="a", text="text a", score=0.0)]
    CrossEncoderReranker(model=RecordingModel()).rerank("my query", candidates, k=1)

    assert captured["pairs"] == [("my query", "text a")]
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest tests/unit/test_reranking.py -v
```

Expected: FAIL — both tests raise `TypeError: CrossEncoderReranker() takes no arguments` (the stub constructor doesn't accept `model=`).

- [ ] **Step 3: Write the implementation**

Replace the `CrossEncoderReranker` class in `src/ragdemo/reranking.py` (keep `Reranker` Protocol and the `from ragdemo.retrieval import Chunk` import unchanged):

```python
"""Cross-encoder reranking of retrieval candidates (proposal.md Stage 2)."""

from typing import Protocol

from ragdemo.config import settings
from ragdemo.retrieval import Chunk


class Reranker(Protocol):
    """Anything that can rescore and truncate a candidate list."""

    def rerank(self, query: str, candidates: list[Chunk], k: int) -> list[Chunk]: ...


class CrossEncoderReranker:
    """Reranker backed by a sentence-transformers cross-encoder model.

    Loads the model lazily on first use (or accepts one directly, for
    tests) since constructing a real CrossEncoder downloads/loads weights.
    """

    def __init__(self, model=None):
        self._model = model

    def _get_model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(settings.reranker_model)
        return self._model

    def rerank(self, query: str, candidates: list[Chunk], k: int) -> list[Chunk]:
        model = self._get_model()
        pairs = [(query, c.text) for c in candidates]
        scores = model.predict(pairs)
        ranked = sorted(zip(candidates, scores), key=lambda pair: pair[1], reverse=True)
        return [Chunk(id=c.id, text=c.text, score=float(score)) for c, score in ranked[:k]]
```

- [ ] **Step 4: Run test to verify it passes**

```bash
uv run pytest tests/unit/test_reranking.py -v
```

Expected: 2 passed.

- [ ] **Step 5: Stage for review**

```bash
git add src/ragdemo/reranking.py tests/unit/test_reranking.py
```

---

### Task 9: `rewriting.py` — real `LLMQueryRewriter`

**Files:**
- Modify: `src/ragdemo/rewriting.py`
- Create: `tests/unit/test_rewriting.py`

**Interfaces:**
- Consumes: `ollama_client.chat(prompt, model, client=None)` (Task 4), `settings.generation_model` (existing).
- Produces: `LLMQueryRewriter.rewrite(query: str) -> str` (unchanged signature) — consumed by `pipeline.py` (existing, unchanged) and `cli.py`'s `eval` command (Task 12).

- [ ] **Step 1: Write the failing test**

Create `tests/unit/test_rewriting.py`:

```python
"""Tests for ragdemo.rewriting.LLMQueryRewriter (ollama_client.chat faked)."""

from ragdemo.config import settings
from ragdemo.rewriting import LLMQueryRewriter


def test_rewrite_returns_stripped_model_response(monkeypatch):
    captured = {}

    def fake_chat(prompt, model):
        captured["prompt"] = prompt
        captured["model"] = model
        return '  "which language first implemented garbage collection"  \n'

    monkeypatch.setattr("ragdemo.rewriting.ollama_chat", fake_chat)

    result = LLMQueryRewriter().rewrite("which language did GC first?")

    assert result == "which language first implemented garbage collection"
    assert "which language did GC first?" in captured["prompt"]
    assert captured["model"] == settings.generation_model
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest tests/unit/test_rewriting.py -v
```

Expected: FAIL with `NotImplementedError: LLMQueryRewriter.rewrite: pipeline logic not yet implemented`.

- [ ] **Step 3: Write the implementation**

Replace `src/ragdemo/rewriting.py`:

```python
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


class QueryRewriter(Protocol):
    """Anything that can turn a query into a clarified/decomposed one."""

    def rewrite(self, query: str) -> str: ...


class LLMQueryRewriter:
    """Query rewriter backed by the generation LLM via Ollama."""

    def rewrite(self, query: str) -> str:
        prompt = _REWRITE_PROMPT.format(query=query)
        return ollama_chat(prompt, settings.generation_model).strip().strip('"')
```

- [ ] **Step 4: Run test to verify it passes**

```bash
uv run pytest tests/unit/test_rewriting.py -v
```

Expected: 1 passed.

- [ ] **Step 5: Stage for review**

```bash
git add src/ragdemo/rewriting.py tests/unit/test_rewriting.py
```

---

### Task 10: `generation.py` — real `OllamaGenerator`

**Files:**
- Modify: `src/ragdemo/generation.py`
- Create: `tests/unit/test_generation.py`

**Interfaces:**
- Consumes: `ollama_client.chat(prompt, model, client=None)` (Task 4), `settings.generation_model` (existing).
- Produces: `OllamaGenerator.generate(query: str, context: list[Chunk]) -> str` (unchanged signature) — consumed by `pipeline.py` (existing, unchanged) and `cli.py`'s `eval` command (Task 12).

- [ ] **Step 1: Write the failing test**

Create `tests/unit/test_generation.py`:

```python
"""Tests for ragdemo.generation.OllamaGenerator (ollama_client.chat faked)."""

from ragdemo.config import settings
from ragdemo.generation import OllamaGenerator
from ragdemo.retrieval import Chunk


def test_generate_returns_stripped_model_response_and_includes_context(monkeypatch):
    captured = {}

    def fake_chat(prompt, model):
        captured["prompt"] = prompt
        captured["model"] = model
        return "  Lisp introduced garbage collection in 1959.  "

    monkeypatch.setattr("ragdemo.generation.ollama_chat", fake_chat)

    context = [Chunk(id="lisp-0", text="Lisp introduced garbage collection.", score=1.0)]
    result = OllamaGenerator().generate("Which language had GC first?", context)

    assert result == "Lisp introduced garbage collection in 1959."
    assert "[lisp-0] Lisp introduced garbage collection." in captured["prompt"]
    assert "Which language had GC first?" in captured["prompt"]
    assert captured["model"] == settings.generation_model
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest tests/unit/test_generation.py -v
```

Expected: FAIL with `NotImplementedError: OllamaGenerator.generate: pipeline logic not yet implemented`.

- [ ] **Step 3: Write the implementation**

Replace `src/ragdemo/generation.py`:

```python
"""Final answer generation from a query and its supporting chunks."""

from typing import Protocol

from ragdemo.config import settings
from ragdemo.ollama_client import chat as ollama_chat
from ragdemo.retrieval import Chunk

_GENERATION_PROMPT = """Answer the question using ONLY the information in the context below. If the
context does not contain enough information to answer, say so explicitly
instead of guessing.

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
```

- [ ] **Step 4: Run test to verify it passes**

```bash
uv run pytest tests/unit/test_generation.py -v
```

Expected: 1 passed.

- [ ] **Step 5: Stage for review**

```bash
git add src/ragdemo/generation.py tests/unit/test_generation.py
```

---

### Task 11: `cli.py` — new `index` command

**Files:**
- Modify: `src/ragdemo/cli.py`
- Modify: `tests/unit/test_cli.py`

**Interfaces:**
- Consumes: `chunk_document` (Task 2), `build_index` (Task 6), `OllamaUnavailableError` (Task 4), `settings.corpus_dir`/`chunk_size_tokens`/`chunk_overlap_tokens`/`chroma_dir` (existing/Task 1).
- Produces: the `ragdemo index` CLI command — not consumed elsewhere in this plan (a user-invoked entry point).

- [ ] **Step 1: Write the failing test**

Replace `tests/unit/test_cli.py`:

```python
"""Tests for ragdemo.cli (stage classes and build_index faked — no real
Chroma/Ollama; see tests/integration for the real end-to-end flow)."""

from click.testing import CliRunner

from ragdemo.cli import main
from ragdemo.config import Settings


def test_cli_help_lists_eval_and_index_commands():
    result = CliRunner().invoke(main, ["--help"])
    assert result.exit_code == 0
    assert "eval" in result.output
    assert "index" in result.output


def test_cli_index_reports_chunk_and_document_count(tmp_path, monkeypatch):
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "README.md").write_text("not corpus content", encoding="utf-8")
    (corpus_dir / "lisp.md").write_text(
        "Lisp introduced garbage collection. " * 5, encoding="utf-8"
    )

    monkeypatch.setattr(
        "ragdemo.cli.settings",
        Settings(corpus_dir=corpus_dir, chunk_size_tokens=5, chunk_overlap_tokens=1),
    )
    captured = {}

    def fake_build_index(chunk_ids, chunk_texts, persist_dir):
        captured["chunk_ids"] = chunk_ids
        captured["chunk_texts"] = chunk_texts

    monkeypatch.setattr("ragdemo.cli.build_index", fake_build_index)

    result = CliRunner().invoke(main, ["index"])

    assert result.exit_code == 0, result.output
    assert "Indexed" in result.output
    assert captured["chunk_texts"]
    assert all(cid.startswith("lisp-") for cid in captured["chunk_ids"])


def test_cli_index_reports_error_when_corpus_empty(tmp_path, monkeypatch):
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    monkeypatch.setattr("ragdemo.cli.settings", Settings(corpus_dir=empty_dir))

    result = CliRunner().invoke(main, ["index"])

    assert result.exit_code != 0
    assert "No corpus documents found" in result.output


def test_cli_eval_reports_not_yet_implemented():
    result = CliRunner().invoke(main, ["eval"])
    assert result.exit_code != 0
    assert "not yet implemented" in result.output
```

(`test_cli_eval_reports_not_yet_implemented` is kept as-is for this task — `eval` becomes real in Task 12, where this test is replaced.)

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest tests/unit/test_cli.py -v
```

Expected: FAIL — the two new `index`-related tests fail with `Error: No such command 'index'.`; the other two pass unchanged.

- [ ] **Step 3: Write the implementation**

Modify `src/ragdemo/cli.py` — add imports and the `index` command, keep the existing `eval` stub as-is for this task:

```python
"""Command-line entry point: `ragdemo eval` runs the batch comparison
harness (proposal.md §5) across all three stages."""

import click

from ragdemo.chunking import chunk_document
from ragdemo.config import settings
from ragdemo.index import build_index
from ragdemo.ollama_client import OllamaUnavailableError


@click.group()
def main() -> None:
    """ragdemo: naive retrieval vs. reranking vs. agentic RAG, compared."""


@main.command()
def index() -> None:
    """Rebuild the ChromaDB index from corpus/ (proposal.md §2)."""
    md_files = sorted(p for p in settings.corpus_dir.rglob("*.md") if p.name != "README.md")
    if not md_files:
        raise click.ClickException(f"No corpus documents found under {settings.corpus_dir}.")

    chunk_ids: list[str] = []
    chunk_texts: list[str] = []
    for path in md_files:
        text = path.read_text(encoding="utf-8")
        for i, chunk in enumerate(
            chunk_document(text, settings.chunk_size_tokens, settings.chunk_overlap_tokens)
        ):
            chunk_ids.append(f"{path.stem}-{i}")
            chunk_texts.append(chunk)

    try:
        build_index(chunk_ids, chunk_texts, settings.chroma_dir)
    except OllamaUnavailableError as exc:
        raise click.ClickException(str(exc)) from exc

    click.echo(f"Indexed {len(chunk_texts)} chunks from {len(md_files)} documents.")


@main.command()
def eval() -> None:
    """Run all three stages over eval/queries.yaml and write results/.

    Not yet implemented — requires the retrieval/reranking/rewriting/
    generation modules to have real (non-stub) implementations first.
    """
    raise click.ClickException("eval: pipeline logic not yet implemented")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

```bash
uv run pytest tests/unit/test_cli.py -v
```

Expected: 4 passed.

- [ ] **Step 5: Stage for review**

```bash
git add src/ragdemo/cli.py tests/unit/test_cli.py
```

---

### Task 12: `cli.py` — real `eval` command

**Files:**
- Modify: `src/ragdemo/cli.py`
- Modify: `tests/unit/test_cli.py`

**Interfaces:**
- Consumes: `ChromaRetriever` (Task 7), `CrossEncoderReranker` (Task 8), `LLMQueryRewriter` (Task 9), `OllamaGenerator` (Task 10), `run_stage1/2/3` (existing `pipeline.py`, unchanged), `recall_at_k`/`mean_reciprocal_rank` (existing `metrics.py`, unchanged), `settings.queries_path`/`retrieval_k`/`rerank_candidate_k`/`results_dir` (existing/Task 1), `OllamaUnavailableError` (Task 4).
- Produces: the `ragdemo eval` CLI command, `results/per_query_log.csv`, `results/comparison.csv`, `results/ambiguous_accuracy.png` — not consumed elsewhere in this plan (a user-invoked entry point; see design doc for why the chart is a retrieval-recall proxy, not judged accuracy).

- [ ] **Step 1: Write the failing test**

Replace `tests/unit/test_cli.py`'s `test_cli_eval_reports_not_yet_implemented` with:

```python
import pandas as pd

from ragdemo.retrieval import Chunk


def test_cli_eval_writes_comparison_and_per_query_csvs(tmp_path, monkeypatch):
    queries_path = tmp_path / "queries.yaml"
    queries_path.write_text(
        'queries:\n'
        '  - id: q01\n'
        '    text: "which language first had GC?"\n'
        "    ambiguous: true\n"
        '    ground_truth_chunk_ids: ["lisp-0"]\n',
        encoding="utf-8",
    )
    results_dir = tmp_path / "results"
    monkeypatch.setattr(
        "ragdemo.cli.settings", Settings(queries_path=queries_path, results_dir=results_dir)
    )

    class FakeRetriever:
        def retrieve(self, query, k):
            return [Chunk(id="lisp-0", text="Lisp had GC.", score=1.0)]

    class FakeReranker:
        def rerank(self, query, candidates, k):
            return candidates[:k]

    class FakeRewriter:
        def rewrite(self, query):
            return f"rewritten: {query}"

    class FakeGenerator:
        def generate(self, query, context):
            return "Lisp."

    monkeypatch.setattr("ragdemo.cli.ChromaRetriever", FakeRetriever)
    monkeypatch.setattr("ragdemo.cli.CrossEncoderReranker", FakeReranker)
    monkeypatch.setattr("ragdemo.cli.LLMQueryRewriter", FakeRewriter)
    monkeypatch.setattr("ragdemo.cli.OllamaGenerator", FakeGenerator)

    result = CliRunner().invoke(main, ["eval"])

    assert result.exit_code == 0, result.output
    assert (results_dir / "per_query_log.csv").exists()
    assert (results_dir / "comparison.csv").exists()
    assert (results_dir / "ambiguous_accuracy.png").exists()

    per_query = pd.read_csv(results_dir / "per_query_log.csv")
    assert len(per_query) == 3
    assert set(per_query["stage"]) == {"stage1_naive", "stage2_rerank", "stage3_agentic"}
    assert (per_query["recall_at_k"] == 1.0).all()


def test_cli_eval_reports_error_when_no_query_file(tmp_path, monkeypatch):
    monkeypatch.setattr("ragdemo.cli.settings", Settings(queries_path=tmp_path / "missing.yaml"))

    result = CliRunner().invoke(main, ["eval"])

    assert result.exit_code != 0
    assert "No query file found" in result.output
```

Add `import pandas as pd` and `from ragdemo.retrieval import Chunk` to the top of `tests/unit/test_cli.py` alongside the existing imports (`Settings` is already imported from Task 11).

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest tests/unit/test_cli.py -v
```

Expected: FAIL — the two new `eval` tests fail (`AttributeError`/`ImportError` — `ChromaRetriever` etc. aren't imported into `ragdemo.cli` yet, and `eval` still raises the stub `ClickException`).

- [ ] **Step 3: Write the implementation**

Modify `src/ragdemo/cli.py` — add imports and replace the `eval` command:

```python
"""Command-line entry point: `ragdemo eval` runs the batch comparison
harness (proposal.md §5) across all three stages."""

import matplotlib

matplotlib.use("Agg")

import click
import matplotlib.pyplot as plt
import pandas as pd
import yaml

from ragdemo.chunking import chunk_document
from ragdemo.config import settings
from ragdemo.generation import OllamaGenerator
from ragdemo.index import build_index
from ragdemo.metrics import mean_reciprocal_rank, recall_at_k
from ragdemo.ollama_client import OllamaUnavailableError
from ragdemo.pipeline import run_stage1, run_stage2, run_stage3
from ragdemo.reranking import CrossEncoderReranker
from ragdemo.retrieval import ChromaRetriever
from ragdemo.rewriting import LLMQueryRewriter


@click.group()
def main() -> None:
    """ragdemo: naive retrieval vs. reranking vs. agentic RAG, compared."""


@main.command()
def index() -> None:
    """Rebuild the ChromaDB index from corpus/ (proposal.md §2)."""
    md_files = sorted(p for p in settings.corpus_dir.rglob("*.md") if p.name != "README.md")
    if not md_files:
        raise click.ClickException(f"No corpus documents found under {settings.corpus_dir}.")

    chunk_ids: list[str] = []
    chunk_texts: list[str] = []
    for path in md_files:
        text = path.read_text(encoding="utf-8")
        for i, chunk in enumerate(
            chunk_document(text, settings.chunk_size_tokens, settings.chunk_overlap_tokens)
        ):
            chunk_ids.append(f"{path.stem}-{i}")
            chunk_texts.append(chunk)

    try:
        build_index(chunk_ids, chunk_texts, settings.chroma_dir)
    except OllamaUnavailableError as exc:
        raise click.ClickException(str(exc)) from exc

    click.echo(f"Indexed {len(chunk_texts)} chunks from {len(md_files)} documents.")


@main.command()
def eval() -> None:
    """Run all three stages over eval/queries.yaml and write results/."""
    if not settings.queries_path.exists():
        raise click.ClickException(f"No query file found at {settings.queries_path}.")

    queries = yaml.safe_load(settings.queries_path.read_text(encoding="utf-8"))["queries"]

    retriever = ChromaRetriever()
    reranker = CrossEncoderReranker()
    rewriter = LLMQueryRewriter()
    generator = OllamaGenerator()

    rows: list[dict] = []
    try:
        for entry in queries:
            query_text = entry["text"]
            relevant_ids = set(entry.get("ground_truth_chunk_ids", []))
            ambiguous = bool(entry.get("ambiguous", False))

            stage_results = (
                run_stage1(query_text, retriever, generator, settings.retrieval_k),
                run_stage2(
                    query_text,
                    retriever,
                    reranker,
                    generator,
                    settings.retrieval_k,
                    settings.rerank_candidate_k,
                ),
                run_stage3(
                    query_text,
                    rewriter,
                    retriever,
                    reranker,
                    generator,
                    settings.retrieval_k,
                    settings.rerank_candidate_k,
                ),
            )
            for result in stage_results:
                log = result.log
                rows.append(
                    {
                        "query_id": entry["id"],
                        "query": log.query,
                        "stage": log.stage,
                        "ambiguous": ambiguous,
                        "retrieved_ids": ";".join(log.retrieved_ids),
                        "rewritten_query": log.rewritten_query or "",
                        "llm_call_count": log.llm_call_count,
                        "retrieval_latency_ms": log.retrieval_latency_ms,
                        "generation_latency_ms": log.generation_latency_ms,
                        "answer": log.answer,
                        "recall_at_k": recall_at_k(log.retrieved_ids, relevant_ids),
                        "mrr": mean_reciprocal_rank(log.retrieved_ids, relevant_ids),
                        "faithfulness": "",
                        "accuracy": "",
                    }
                )
    except OllamaUnavailableError as exc:
        raise click.ClickException(str(exc)) from exc
    except RuntimeError as exc:
        raise click.ClickException(str(exc)) from exc

    settings.results_dir.mkdir(parents=True, exist_ok=True)
    per_query = pd.DataFrame(rows)
    per_query.to_csv(settings.results_dir / "per_query_log.csv", index=False)

    comparison = (
        per_query.groupby("stage")[
            ["recall_at_k", "mrr", "retrieval_latency_ms", "generation_latency_ms", "llm_call_count"]
        ]
        .mean()
        .reset_index()
    )
    comparison.to_csv(settings.results_dir / "comparison.csv", index=False)

    ambiguous_rows = per_query[per_query["ambiguous"]]
    chart_path = settings.results_dir / "ambiguous_accuracy.png"
    if ambiguous_rows.empty:
        click.echo(f"No ambiguous queries in the query set — skipping {chart_path}.")
    else:
        ambiguous_recall = ambiguous_rows.groupby("stage")["recall_at_k"].mean()
        fig, ax = plt.subplots()
        ambiguous_recall.plot.bar(ax=ax)
        ax.set_ylabel("Recall@k (retrieval hit rate — not judged answer accuracy)")
        ax.set_title("Retrieval recall on ambiguous queries, by stage")
        fig.tight_layout()
        fig.savefig(chart_path)
        plt.close(fig)

    click.echo(
        f"Wrote {settings.results_dir / 'per_query_log.csv'} and "
        f"{settings.results_dir / 'comparison.csv'}."
    )


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run test to verify it passes**

```bash
uv run pytest tests/unit/test_cli.py -v
```

Expected: 5 passed.

- [ ] **Step 5: Stage for review**

```bash
git add src/ragdemo/cli.py tests/unit/test_cli.py
```

---

### Task 13: Integration tests

**Files:**
- Modify: `pyproject.toml` (`addopts = "-m 'not integration'"`)
- Create: `tests/integration/test_corpus_integration.py`
- Create: `tests/integration/test_reranking_integration.py`
- Create: `tests/integration/test_ollama_integration.py`
- Create: `tests/integration/test_end_to_end_integration.py`
- Delete: `tests/integration/.gitkeep` (no longer an empty directory)

**Interfaces:**
- Consumes: `fetch_wikipedia_corpus` (Task 3), `CrossEncoderReranker` (Task 8), `embed_texts`/`OllamaGenerator`/`LLMQueryRewriter` (Tasks 5, 9, 10), `build_index`/`ChromaRetriever` (Tasks 6-7).
- Produces: nothing consumed elsewhere — these are standalone verification tests.

- [ ] **Step 1: Exclude integration tests from the default `pytest` run**

Modify `pyproject.toml`'s `[tool.pytest.ini_options]` section:

```toml
[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-m 'not integration'"
markers = [
    "integration: slow tests that call real local models via Ollama",
]
```

- [ ] **Step 2: Verify plain `pytest` still passes and remove the placeholder**

```bash
git rm tests/integration/.gitkeep
uv run pytest -v
```

Expected: all existing unit tests pass (integration tests don't exist yet, so nothing to deselect).

- [ ] **Step 3: Write the Wikipedia integration test (real network, no Ollama)**

Create `tests/integration/test_corpus_integration.py`:

```python
"""Integration test: real Wikipedia fetch (network only, no Ollama)."""

import pytest

from ragdemo.corpus import fetch_wikipedia_corpus


@pytest.mark.integration
def test_fetch_wikipedia_corpus_writes_real_lisp_article(tmp_path):
    output_dir = tmp_path / "corpus"

    result = fetch_wikipedia_corpus(["Lisp (programming language)"], output_dir)

    assert len(result) == 1
    content = result[0].read_text(encoding="utf-8")
    assert len(content) > 500
    assert "lisp" in content.lower()
```

- [ ] **Step 4: Write the cross-encoder integration test (real model download, no Ollama)**

Create `tests/integration/test_reranking_integration.py`:

```python
"""Integration test: real sentence-transformers CrossEncoder (network for
model download, no Ollama)."""

import pytest

from ragdemo.reranking import CrossEncoderReranker
from ragdemo.retrieval import Chunk


@pytest.mark.integration
def test_rerank_with_real_cross_encoder_model():
    candidates = [
        Chunk(id="a", text="Fortran is a scientific computing language.", score=0.0),
        Chunk(id="b", text="Lisp introduced garbage collection in 1959.", score=0.0),
    ]

    result = CrossEncoderReranker().rerank(
        "Which language introduced garbage collection?", candidates, k=1
    )

    assert result[0].id == "b"
```

- [ ] **Step 5: Write the Ollama integration tests (require a real local Ollama server — not run in this task)**

Create `tests/integration/test_ollama_integration.py`:

```python
"""Integration tests against a real local Ollama server. Requires Ollama
running with the configured models pulled:
`ollama pull nomic-embed-text`, `ollama pull qwen3.5:9b-q4_K_M`."""

import pytest

from ragdemo.config import settings
from ragdemo.embedding import embed_texts
from ragdemo.generation import OllamaGenerator
from ragdemo.retrieval import Chunk
from ragdemo.rewriting import LLMQueryRewriter


@pytest.mark.integration
def test_embed_texts_returns_real_embedding_vector():
    vectors = embed_texts(["Lisp introduced garbage collection."], settings.embedding_model)

    assert len(vectors) == 1
    assert len(vectors[0]) > 0


@pytest.mark.integration
def test_generate_answers_from_real_ollama_model():
    context = [Chunk(id="lisp-0", text="Lisp introduced garbage collection in 1959.", score=1.0)]

    answer = OllamaGenerator().generate("When did Lisp introduce garbage collection?", context)

    assert "1959" in answer


@pytest.mark.integration
def test_rewrite_returns_nonempty_string_from_real_ollama_model():
    rewritten = LLMQueryRewriter().rewrite("first GC language?")

    assert isinstance(rewritten, str)
    assert len(rewritten) > 0
```

- [ ] **Step 6: Write the end-to-end integration test (requires real Ollama — not run in this task)**

Create `tests/integration/test_end_to_end_integration.py`:

```python
"""Integration test: real ragdemo index + ChromaRetriever end-to-end on a
tiny fixture corpus. Requires Ollama running with nomic-embed-text pulled."""

import pytest

from ragdemo.config import Settings
from ragdemo.index import build_index
from ragdemo.retrieval import ChromaRetriever


@pytest.mark.integration
def test_index_and_retrieve_real_embeddings(tmp_path, monkeypatch):
    chroma_dir = tmp_path / "chroma"
    build_index(
        chunk_ids=["lisp-0", "fortran-0"],
        chunk_texts=[
            "Lisp introduced garbage collection in 1959.",
            "Fortran was designed for scientific computing in the 1950s.",
        ],
        persist_dir=chroma_dir,
    )
    monkeypatch.setattr("ragdemo.retrieval.settings", Settings(chroma_dir=chroma_dir))

    result = ChromaRetriever().retrieve("garbage collection history", k=1)

    assert result[0].id == "lisp-0"
```

- [ ] **Step 7: Run the two integration tests that don't need Ollama**

```bash
uv run pytest -m integration tests/integration/test_corpus_integration.py tests/integration/test_reranking_integration.py -v
```

Expected: 2 passed (real network calls — a real Wikipedia fetch and a real `sentence-transformers` model download+score). The three tests in `test_ollama_integration.py` and `test_end_to_end_integration.py` are **not** run here — no Ollama in this sandbox; run them yourself via `uv run pytest -m integration -v` once Ollama is confirmed serving `nomic-embed-text` and `qwen3.5:9b-q4_K_M`.

- [ ] **Step 8: Confirm the default (non-integration) run is still unaffected**

```bash
uv run pytest -v
```

Expected: same unit tests as before, all passing; none of the 5 new `tests/integration/` tests are collected (deselected by `addopts`).

- [ ] **Step 9: Stage for review**

```bash
git add pyproject.toml tests/integration/test_corpus_integration.py tests/integration/test_reranking_integration.py tests/integration/test_ollama_integration.py tests/integration/test_end_to_end_integration.py
git add tests/integration/.gitkeep
```

(The second `git add` stages the deletion recorded by `git rm` in Step 2.)

---

### Task 14: Final Verification

**Files:** none (verification only).

**Interfaces:** none.

- [ ] **Step 1: Run the full default unit test suite**

```bash
uv run pytest -v
```

Expected: all unit tests from Tasks 1-12 pass (`test_config.py`, `test_chunking.py`, `test_corpus.py`, `test_ollama_client.py`, `test_embedding.py`, `test_index_and_retrieval.py`, `test_reranking.py`, `test_rewriting.py`, `test_generation.py`, `test_cli.py`, plus the pre-existing `test_metrics.py`, `test_pipeline.py`); no `integration`-marked tests run.

- [ ] **Step 2: Run lint**

```bash
uv run ruff check src tests
```

Expected: no errors. Fix any reported issues before proceeding.

- [ ] **Step 3: Verify the CLI lists both commands**

```bash
uv run ragdemo --help
```

Expected: prints the `ragdemo` group help text listing both `eval` and `index`.

- [ ] **Step 4: Re-run the two Ollama-independent integration tests as a final sanity check**

```bash
uv run pytest -m integration tests/integration/test_corpus_integration.py tests/integration/test_reranking_integration.py -v
```

Expected: 2 passed.

- [ ] **Step 5: Confirm final git status**

```bash
git status
```

Expected: every file created/modified/deleted in Tasks 1-13 is staged (`A`, `AM`, or `D`), nothing committed. Report the status to the user — do not commit or push. Remind the user that `tests/integration/test_ollama_integration.py` and `test_end_to_end_integration.py` still need `uv run pytest -m integration -v` on their machine against their running Ollama server before this work can be considered fully verified.

---

## Self-Review Notes

- **Spec coverage:** every design-doc decision maps to a task — `ollama_client.py` (Task 4), `embed_texts` task-prefix extension (Task 5), `chroma_collection_name`/`queries_path` additive `Settings` fields (Task 1), delete-then-recreate cosine-space index + `score = 1 - distance` (Tasks 6-7), lazy-loaded injectable `CrossEncoderReranker` (Task 8), the two exact prompts (Tasks 9-10), `index` CLI command (Task 11), `eval` CLI command with manual faithfulness/accuracy columns and the honestly-labeled retrieval-recall chart (Task 12), per-module test split + `test_upstream_stubs.py`/`test_stage_stubs.py` removal (Tasks 6-7), integration tests split by what this sandbox can/can't run (Task 13).
- **Placeholder scan:** no TBD/TODO; every step has complete, runnable code.
- **Type consistency:** `Chunk`/`Retriever` (retrieval.py) unchanged and reused everywhere; `embed_texts`'s `task` parameter name and literal values (`"search_document"`/`"search_query"`) are identical across `embedding.py`, `index.py`, and `retrieval.py`; `ollama_client.embed`/`chat`'s `client=` parameter name is consistent across all three callers that could need it for testing (only `ollama_client.py`'s own tests actually use it directly — `embedding.py`/`rewriting.py`/`generation.py` tests monkeypatch the imported `ollama_embed`/`ollama_chat` names instead, which is the simpler seam for those modules).
