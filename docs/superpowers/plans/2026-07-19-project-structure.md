
# Project Structure Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Scaffold the `MLPresentationRAG` repository into the structure approved in `docs/superpowers/specs/2026-07-19-project-structure-design.md` — tooling, package skeleton, stage interfaces, CLI, notebooks, and docs — so later work can implement the actual RAG algorithms (chunking, embedding, reranking, rewriting, generation) inside an already-sound structure instead of inventing it ad hoc.

**Architecture:** A `src/ragdemo` package where each pipeline concern (retrieval, reranking, rewriting, generation) is a small `Protocol` interface plus a not-yet-implemented concrete class; `pipeline.py` composes those interfaces into stage1/stage2/stage3 functions with no knowledge of the concrete implementations, which is what makes the three stages testable now (with fakes) and swappable later (with real Ollama/ChromaDB/cross-encoder implementations). A CLI (`ragdemo`) and a set of notebooks both call the same `pipeline.py` functions.

**Tech Stack:** Python 3.11+, uv (dependency/env management), ChromaDB, sentence-transformers, Ollama (Python client), click, pytest, ruff.

## Global Constraints

- **Never `git commit` or open a pull request.** Every task below ends with `git add` only — leave changes staged for the user to review and commit themselves (per `CLAUDE.md`).
- **src-layout**: all importable code lives under `src/ragdemo/`.
- **uv + pyproject.toml** for dependencies and environment; no `requirements.txt`.
- Every public module, class, and function gets a docstring (1-3 lines; longer only where the *why* isn't obvious). No inline comments narrating what a line does.
- `corpus/`, `eval/queries.yaml`, and `results/` are committed. `data/` (embeddings cache, ChromaDB index) is gitignored — it's rebuilt from `corpus/`.
- This plan scaffolds structure and interfaces only. Concrete pipeline algorithms (real Wikipedia acquisition, real chunking, real Ollama calls, real ChromaDB indexing) are explicitly **out of scope** — every stub in this plan raises `NotImplementedError` with a message saying so. That work is a follow-up plan.
- `uv` is not yet installed in this environment — Task 1 installs it via `pip install uv` before anything else.

---

### Task 1: Tooling & Directory Skeleton

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `src/ragdemo/__init__.py`
- Create: `corpus/README.md`
- Create: `corpus/ambiguous/.gitkeep`
- Create: `results/.gitkeep`
- Create: `tests/integration/.gitkeep`

**Interfaces:**
- Consumes: nothing (first task).
- Produces: the `ragdemo` package skeleton (empty, importable) and the `uv`-managed environment that every later task installs into and runs tests against.

- [ ] **Step 1: Install uv**

```bash
python -m pip install uv
uv --version
```

Expected: prints a version string like `uv 0.x.x`.

- [ ] **Step 2: Create `pyproject.toml`**

```toml
[project]
name = "ragdemo"
version = "0.1.0"
description = "Naive retrieval vs. cross-encoder reranking vs. agentic RAG, compared on a History of Programming Languages corpus."
requires-python = ">=3.11"
dependencies = [
    "chromadb>=0.5",
    "sentence-transformers>=3.0",
    "ollama>=0.3",
    "click>=8.1",
    "pyyaml>=6.0",
    "matplotlib>=3.9",
    "pandas>=2.2",
]

[project.scripts]
ragdemo = "ragdemo.cli:main"

[dependency-groups]
dev = [
    "pytest>=8.0",
    "ruff>=0.6",
    "jupyter>=1.0",
]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/ragdemo"]

[tool.ruff]
line-length = 100
src = ["src", "tests"]

[tool.pytest.ini_options]
testpaths = ["tests"]
markers = [
    "integration: slow tests that call real local models via Ollama",
]
```

- [ ] **Step 3: Create `.gitignore`**

```
.venv/
__pycache__/
*.pyc
.pytest_cache/
.ruff_cache/
data/
*.egg-info/
.ipynb_checkpoints/
```

- [ ] **Step 4: Create the directory skeleton**

```bash
mkdir -p src/ragdemo tests/unit tests/integration corpus/ambiguous eval notebooks results
```

- [ ] **Step 5: Create placeholder/orientation files**

`src/ragdemo/__init__.py`:

```python
"""ragdemo: naive retrieval vs. cross-encoder reranking vs. agentic RAG,
compared on a History of Programming Languages corpus (see proposal.md)."""
```

`corpus/README.md`:

```markdown
# corpus/

Source documents for the RAG pipeline (proposal.md §2). Populated by
`ragdemo.corpus.fetch_wikipedia_corpus` once that's implemented.

- Top-level `.md` files: Wikipedia articles (history + individual languages).
- `ambiguous/`: hand-written summaries of niche languages, deliberately
  included to create low-coverage queries for the Stage 1 failure case (§2.3).
```

`corpus/ambiguous/.gitkeep` and `results/.gitkeep` and `tests/integration/.gitkeep`: empty files (git doesn't track empty directories; these placeholders are removed once real content lands in each directory).

- [ ] **Step 6: Sync the environment and verify the package imports**

```bash
uv sync
uv run python -c "import ragdemo; print(ragdemo.__doc__)"
```

Expected: prints the docstring from `src/ragdemo/__init__.py` with no errors.

- [ ] **Step 7: Stage for review**

```bash
git add pyproject.toml .gitignore uv.lock src/ragdemo/__init__.py corpus/README.md corpus/ambiguous/.gitkeep results/.gitkeep tests/integration/.gitkeep
```

Do not run `git commit` — leave staged for the user.

---

### Task 2: Config Module

**Files:**
- Create: `src/ragdemo/config.py`
- Test: `tests/unit/test_config.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `Settings` dataclass and module-level `settings` instance — imported by every later module that needs a model name, a `k` value, or a path (`pipeline.py`, `cli.py`, all notebooks).

- [ ] **Step 1: Write the failing test**

`tests/unit/test_config.py`:

```python
from ragdemo.config import Settings, settings


def test_default_settings_have_expected_retrieval_params():
    assert settings.retrieval_k == 5
    assert settings.rerank_candidate_k == 20


def test_settings_paths_are_absolute():
    s = Settings()
    assert s.corpus_dir.is_absolute()
    assert s.chroma_dir.is_absolute()
    assert s.results_dir.is_absolute()
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest tests/unit/test_config.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'ragdemo.config'`.

- [ ] **Step 3: Write the implementation**

`src/ragdemo/config.py`:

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


settings = Settings()
```

- [ ] **Step 4: Run test to verify it passes**

```bash
uv run pytest tests/unit/test_config.py -v
```

Expected: 2 passed.

- [ ] **Step 5: Stage for review**

```bash
git add src/ragdemo/config.py tests/unit/test_config.py
```

---

### Task 3: Metrics Module

**Files:**
- Create: `src/ragdemo/metrics.py`
- Test: `tests/unit/test_metrics.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `recall_at_k(retrieved_ids: list[str], relevant_ids: set[str]) -> float`, `mean_reciprocal_rank(retrieved_ids: list[str], relevant_ids: set[str]) -> float`, `QueryLog` dataclass, and `timer()` context manager — all consumed by `pipeline.py` (Task 6) and, later, the eval harness in `cli.py` (Task 7).

- [ ] **Step 1: Write the failing test**

`tests/unit/test_metrics.py`:

```python
import time

from ragdemo.metrics import mean_reciprocal_rank, recall_at_k, timer


def test_recall_at_k_all_hits():
    assert recall_at_k(["a", "b", "c"], {"a", "c"}) == 1.0


def test_recall_at_k_partial_hit():
    assert recall_at_k(["a", "b"], {"a", "z"}) == 0.5


def test_recall_at_k_empty_relevant_returns_zero():
    assert recall_at_k(["a"], set()) == 0.0


def test_mrr_first_hit_at_rank_two():
    assert mean_reciprocal_rank(["x", "a", "b"], {"a"}) == 0.5


def test_mrr_no_hit_returns_zero():
    assert mean_reciprocal_rank(["x", "y"], {"a"}) == 0.0


def test_timer_measures_positive_elapsed_time():
    with timer() as elapsed:
        time.sleep(0.01)
    assert elapsed[0] > 0
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest tests/unit/test_metrics.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'ragdemo.metrics'`.

- [ ] **Step 3: Write the implementation**

`src/ragdemo/metrics.py`:

```python
"""Evaluation metrics for comparing retrieval stages: Recall@k, MRR, and
latency/call-count logging (proposal.md §5)."""

from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter
from typing import Iterator


def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    """Fraction of relevant_ids that appear anywhere in retrieved_ids.

    Returns 0.0 if relevant_ids is empty.
    """
    if not relevant_ids:
        return 0.0
    hits = relevant_ids.intersection(retrieved_ids)
    return len(hits) / len(relevant_ids)


def mean_reciprocal_rank(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    """1/rank of the first relevant id in retrieved_ids, 0.0 if none found."""
    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in relevant_ids:
            return 1.0 / rank
    return 0.0


@dataclass
class QueryLog:
    """Per-query record of what a stage did, for the comparison harness."""

    query: str
    stage: str
    retrieved_ids: list[str]
    rewritten_query: str | None = None
    llm_call_count: int = 0
    retrieval_latency_ms: float = 0.0
    generation_latency_ms: float = 0.0
    answer: str = ""


@contextmanager
def timer() -> Iterator[list[float]]:
    """Context manager yielding a 1-item list; on exit it holds elapsed ms.

    Usage:
        with timer() as elapsed:
            do_work()
        elapsed[0]  # milliseconds spent in the `with` block
    """
    box: list[float] = [0.0]
    start = perf_counter()
    try:
        yield box
    finally:
        box[0] = (perf_counter() - start) * 1000
```

- [ ] **Step 4: Run test to verify it passes**

```bash
uv run pytest tests/unit/test_metrics.py -v
```

Expected: 6 passed.

- [ ] **Step 5: Stage for review**

```bash
git add src/ragdemo/metrics.py tests/unit/test_metrics.py
```

---

### Task 4: Stage Interfaces (retrieval, reranking, rewriting, generation)

**Files:**
- Create: `src/ragdemo/retrieval.py`
- Create: `src/ragdemo/reranking.py`
- Create: `src/ragdemo/rewriting.py`
- Create: `src/ragdemo/generation.py`
- Test: `tests/unit/test_stage_stubs.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `Chunk` dataclass and `Retriever`/`Reranker`/`QueryRewriter`/`Generator` `Protocol`s, plus stub classes `ChromaRetriever`, `CrossEncoderReranker`, `LLMQueryRewriter`, `OllamaGenerator` (each raising `NotImplementedError`) — consumed by `pipeline.py` (Task 6) as the types its functions are written against.

- [ ] **Step 1: Write the failing test**

`tests/unit/test_stage_stubs.py`:

```python
import pytest

from ragdemo.generation import OllamaGenerator
from ragdemo.reranking import CrossEncoderReranker
from ragdemo.retrieval import Chunk, ChromaRetriever
from ragdemo.rewriting import LLMQueryRewriter


def test_chroma_retriever_not_yet_implemented():
    with pytest.raises(NotImplementedError):
        ChromaRetriever().retrieve("query", k=5)


def test_cross_encoder_reranker_not_yet_implemented():
    candidate = Chunk(id="c0", text="text", score=0.5)
    with pytest.raises(NotImplementedError):
        CrossEncoderReranker().rerank("query", [candidate], k=1)


def test_llm_query_rewriter_not_yet_implemented():
    with pytest.raises(NotImplementedError):
        LLMQueryRewriter().rewrite("query")


def test_ollama_generator_not_yet_implemented():
    with pytest.raises(NotImplementedError):
        OllamaGenerator().generate("query", [])
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest tests/unit/test_stage_stubs.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'ragdemo.retrieval'`.

- [ ] **Step 3: Write the implementation**

`src/ragdemo/retrieval.py`:

```python
"""Naive top-k retrieval over the persisted vector store (proposal.md
Stage 1). Defines the Retriever interface every stage composes against."""

from dataclasses import dataclass
from typing import Protocol


@dataclass
class Chunk:
    """A retrieved corpus chunk with its similarity/rerank score."""

    id: str
    text: str
    score: float


class Retriever(Protocol):
    """Anything that can turn a query into ranked chunks."""

    def retrieve(self, query: str, k: int) -> list[Chunk]: ...


class ChromaRetriever:
    """Retriever backed by a persisted ChromaDB collection.

    Not yet implemented — wiring up the real Ollama embedding call and
    ChromaDB query is pipeline-algorithm work, tracked separately from
    this structural scaffolding.
    """

    def retrieve(self, query: str, k: int) -> list[Chunk]:
        raise NotImplementedError(
            "ChromaRetriever.retrieve: pipeline logic not yet implemented"
        )
```

`src/ragdemo/reranking.py`:

```python
"""Cross-encoder reranking of retrieval candidates (proposal.md Stage 2)."""

from typing import Protocol

from ragdemo.retrieval import Chunk


class Reranker(Protocol):
    """Anything that can rescore and truncate a candidate list."""

    def rerank(self, query: str, candidates: list[Chunk], k: int) -> list[Chunk]: ...


class CrossEncoderReranker:
    """Reranker backed by a sentence-transformers cross-encoder model.

    Not yet implemented — see `ChromaRetriever` docstring.
    """

    def rerank(self, query: str, candidates: list[Chunk], k: int) -> list[Chunk]:
        raise NotImplementedError(
            "CrossEncoderReranker.rerank: pipeline logic not yet implemented"
        )
```

`src/ragdemo/rewriting.py`:

```python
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
```

`src/ragdemo/generation.py`:

```python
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
```

- [ ] **Step 4: Run test to verify it passes**

```bash
uv run pytest tests/unit/test_stage_stubs.py -v
```

Expected: 4 passed.

- [ ] **Step 5: Stage for review**

```bash
git add src/ragdemo/retrieval.py src/ragdemo/reranking.py src/ragdemo/rewriting.py src/ragdemo/generation.py tests/unit/test_stage_stubs.py
```

---

### Task 5: Upstream Stub Modules (corpus, chunking, embedding, index)

**Files:**
- Create: `src/ragdemo/corpus.py`
- Create: `src/ragdemo/chunking.py`
- Create: `src/ragdemo/embedding.py`
- Create: `src/ragdemo/index.py`
- Test: `tests/unit/test_upstream_stubs.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `fetch_wikipedia_corpus`, `chunk_document`, `embed_texts`, `build_index` function signatures — the follow-up algorithm-implementation plan fills these in; nothing later in *this* plan calls them.

- [ ] **Step 1: Write the failing test**

`tests/unit/test_upstream_stubs.py`:

```python
from pathlib import Path

import pytest

from ragdemo.chunking import chunk_document
from ragdemo.corpus import fetch_wikipedia_corpus
from ragdemo.embedding import embed_texts
from ragdemo.index import build_index


def test_fetch_wikipedia_corpus_not_yet_implemented():
    with pytest.raises(NotImplementedError):
        fetch_wikipedia_corpus(["Lisp"], Path("corpus"))


def test_chunk_document_not_yet_implemented():
    with pytest.raises(NotImplementedError):
        chunk_document("some text", chunk_size_tokens=400, overlap_tokens=50)


def test_embed_texts_not_yet_implemented():
    with pytest.raises(NotImplementedError):
        embed_texts(["some text"], model="nomic-embed-text")


def test_build_index_not_yet_implemented():
    with pytest.raises(NotImplementedError):
        build_index(["c0"], ["some text"], Path("data/chroma"))
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest tests/unit/test_upstream_stubs.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'ragdemo.corpus'`.

- [ ] **Step 3: Write the implementation**

`src/ragdemo/corpus.py`:

```python
"""Corpus acquisition and cleaning (proposal.md §2.2): pulls Wikipedia
articles into corpus/ as versioned Markdown files."""

from pathlib import Path


def fetch_wikipedia_corpus(topics: list[str], output_dir: Path) -> list[Path]:
    """Fetch each topic's Wikipedia article and save it as Markdown.

    Not yet implemented — acquisition logic is a follow-up plan; this
    module only fixes the interface future work fills in.
    """
    raise NotImplementedError(
        "fetch_wikipedia_corpus: acquisition logic not yet implemented"
    )
```

`src/ragdemo/chunking.py`:

```python
"""Splits corpus documents into ~300-500 token chunks (proposal.md §2.1)."""


def chunk_document(text: str, chunk_size_tokens: int, overlap_tokens: int) -> list[str]:
    """Split text into overlapping token-sized chunks.

    Not yet implemented — see `ragdemo.corpus` docstring.
    """
    raise NotImplementedError("chunk_document: chunking logic not yet implemented")
```

`src/ragdemo/embedding.py`:

```python
"""Embeds text via the configured Ollama embedding model (proposal.md §3)."""


def embed_texts(texts: list[str], model: str) -> list[list[float]]:
    """Return one embedding vector per input text.

    Not yet implemented — see `ragdemo.corpus` docstring.
    """
    raise NotImplementedError("embed_texts: embedding logic not yet implemented")
```

`src/ragdemo/index.py`:

```python
"""Builds and persists the ChromaDB collection used by ragdemo.retrieval."""

from pathlib import Path


def build_index(chunk_ids: list[str], chunk_texts: list[str], persist_dir: Path) -> None:
    """Embed and persist chunks into a ChromaDB collection at persist_dir.

    Not yet implemented — see `ragdemo.corpus` docstring.
    """
    raise NotImplementedError("build_index: indexing logic not yet implemented")
```

- [ ] **Step 4: Run test to verify it passes**

```bash
uv run pytest tests/unit/test_upstream_stubs.py -v
```

Expected: 4 passed.

- [ ] **Step 5: Stage for review**

```bash
git add src/ragdemo/corpus.py src/ragdemo/chunking.py src/ragdemo/embedding.py src/ragdemo/index.py tests/unit/test_upstream_stubs.py
```

---

### Task 6: Pipeline Composition

**Files:**
- Create: `src/ragdemo/pipeline.py`
- Test: `tests/unit/test_pipeline.py`

**Interfaces:**
- Consumes: `Chunk`, `Retriever` (`retrieval.py`); `Reranker` (`reranking.py`); `QueryRewriter` (`rewriting.py`); `Generator` (`generation.py`); `QueryLog`, `timer` (`metrics.py`).
- Produces: `PipelineResult` dataclass and `run_stage1(query, retriever, generator, k) -> PipelineResult`, `run_stage2(query, retriever, reranker, generator, k, candidate_k) -> PipelineResult`, `run_stage3(query, rewriter, retriever, reranker, generator, k, candidate_k) -> PipelineResult` — consumed by `cli.py` (Task 7) and the notebooks (Task 9).

- [ ] **Step 1: Write the failing test**

`tests/unit/test_pipeline.py`:

```python
from ragdemo.pipeline import run_stage1, run_stage2, run_stage3
from ragdemo.retrieval import Chunk

CHUNKS = [Chunk(id=f"c{i}", text=f"text {i}", score=1.0 - i * 0.1) for i in range(5)]


class FakeRetriever:
    def __init__(self, chunks: list[Chunk]):
        self._chunks = chunks

    def retrieve(self, query: str, k: int) -> list[Chunk]:
        return self._chunks[:k]


class FakeReranker:
    def rerank(self, query: str, candidates: list[Chunk], k: int) -> list[Chunk]:
        return list(reversed(candidates))[:k]


class FakeGenerator:
    def __init__(self):
        self.calls: list[tuple[str, list[Chunk]]] = []

    def generate(self, query: str, context: list[Chunk]) -> str:
        self.calls.append((query, context))
        return f"answer for: {query}"


class FakeRewriter:
    def rewrite(self, query: str) -> str:
        return f"rewritten: {query}"


def test_stage1_retrieves_top_k_and_generates_once():
    generator = FakeGenerator()
    result = run_stage1("query", FakeRetriever(CHUNKS), generator, k=3)
    assert result.log.retrieved_ids == ["c0", "c1", "c2"]
    assert result.log.llm_call_count == 1
    assert len(generator.calls) == 1


def test_stage2_reranks_over_fetched_candidates():
    generator = FakeGenerator()
    result = run_stage2(
        "query", FakeRetriever(CHUNKS), FakeReranker(), generator, k=2, candidate_k=5
    )
    assert result.log.retrieved_ids == ["c4", "c3"]
    assert result.log.stage == "stage2_rerank"


def test_stage3_rewrites_query_before_stage2_and_counts_two_llm_calls():
    generator = FakeGenerator()
    result = run_stage3(
        "ambiguous query",
        FakeRewriter(),
        FakeRetriever(CHUNKS),
        FakeReranker(),
        generator,
        k=2,
        candidate_k=5,
    )
    assert result.log.query == "ambiguous query"
    assert result.log.rewritten_query == "rewritten: ambiguous query"
    assert result.log.llm_call_count == 2
    assert generator.calls[0][0] == "rewritten: ambiguous query"
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest tests/unit/test_pipeline.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'ragdemo.pipeline'`.

- [ ] **Step 3: Write the implementation**

`src/ragdemo/pipeline.py`:

```python
"""Composes the shared stage modules into the three pipelines the
proposal compares (proposal.md §4): naive retrieval, cross-encoder
reranking, and agentic query rewriting."""

from dataclasses import dataclass

from ragdemo.generation import Generator
from ragdemo.metrics import QueryLog, timer
from ragdemo.reranking import Reranker
from ragdemo.retrieval import Retriever
from ragdemo.rewriting import QueryRewriter


@dataclass
class PipelineResult:
    """What every stage returns, so the eval harness can treat them alike."""

    log: QueryLog
    answer: str


def run_stage1(query: str, retriever: Retriever, generator: Generator, k: int) -> PipelineResult:
    """Naive retrieval: embed + top-k similarity search, straight to generation."""
    with timer() as retrieval_ms:
        chunks = retriever.retrieve(query, k)
    with timer() as generation_ms:
        answer = generator.generate(query, chunks)
    log = QueryLog(
        query=query,
        stage="stage1_naive",
        retrieved_ids=[c.id for c in chunks],
        llm_call_count=1,
        retrieval_latency_ms=retrieval_ms[0],
        generation_latency_ms=generation_ms[0],
        answer=answer,
    )
    return PipelineResult(log=log, answer=answer)


def run_stage2(
    query: str,
    retriever: Retriever,
    reranker: Reranker,
    generator: Generator,
    k: int,
    candidate_k: int,
) -> PipelineResult:
    """Over-fetch candidates, rerank with the cross-encoder, then generate."""
    with timer() as retrieval_ms:
        candidates = retriever.retrieve(query, candidate_k)
        chunks = reranker.rerank(query, candidates, k)
    with timer() as generation_ms:
        answer = generator.generate(query, chunks)
    log = QueryLog(
        query=query,
        stage="stage2_rerank",
        retrieved_ids=[c.id for c in chunks],
        llm_call_count=1,
        retrieval_latency_ms=retrieval_ms[0],
        generation_latency_ms=generation_ms[0],
        answer=answer,
    )
    return PipelineResult(log=log, answer=answer)


def run_stage3(
    query: str,
    rewriter: QueryRewriter,
    retriever: Retriever,
    reranker: Reranker,
    generator: Generator,
    k: int,
    candidate_k: int,
) -> PipelineResult:
    """Rewrite the (possibly ambiguous) query, then run the stage 2 pipeline on it."""
    rewritten = rewriter.rewrite(query)
    result = run_stage2(rewritten, retriever, reranker, generator, k, candidate_k)
    result.log.query = query
    result.log.rewritten_query = rewritten
    result.log.llm_call_count += 1
    return result
```

- [ ] **Step 4: Run test to verify it passes**

```bash
uv run pytest tests/unit/test_pipeline.py -v
```

Expected: 3 passed.

- [ ] **Step 5: Stage for review**

```bash
git add src/ragdemo/pipeline.py tests/unit/test_pipeline.py
```

---

### Task 7: CLI Skeleton

**Files:**
- Create: `src/ragdemo/cli.py`
- Test: `tests/unit/test_cli.py`

**Interfaces:**
- Consumes: nothing yet (the `eval` command will consume `pipeline.py`'s `run_stage1/2/3` once concrete retriever/reranker/generator implementations exist — that wiring is out of scope here).
- Produces: `main` — the `click` group installed as the `ragdemo` console script (`pyproject.toml`'s `[project.scripts]`, already set in Task 1).

- [ ] **Step 1: Write the failing test**

`tests/unit/test_cli.py`:

```python
from click.testing import CliRunner

from ragdemo.cli import main


def test_cli_help_lists_eval_command():
    result = CliRunner().invoke(main, ["--help"])
    assert result.exit_code == 0
    assert "eval" in result.output


def test_cli_eval_reports_not_yet_implemented():
    result = CliRunner().invoke(main, ["eval"])
    assert result.exit_code != 0
    assert "not yet implemented" in result.output
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest tests/unit/test_cli.py -v
```

Expected: FAIL with `ModuleNotFoundError: No module named 'ragdemo.cli'`.

- [ ] **Step 3: Write the implementation**

`src/ragdemo/cli.py`:

```python
"""Command-line entry point: `ragdemo eval` runs the batch comparison
harness (proposal.md §5) across all three stages."""

import click


@click.group()
def main() -> None:
    """ragdemo: naive retrieval vs. reranking vs. agentic RAG, compared."""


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

Expected: 2 passed.

- [ ] **Step 5: Stage for review**

```bash
git add src/ragdemo/cli.py tests/unit/test_cli.py
```

---

### Task 8: Eval Query Template

**Files:**
- Create: `eval/queries.yaml`

**Interfaces:**
- Consumes: nothing.
- Produces: the fixed query file the (future) `ragdemo eval` implementation reads; schema documented inline for whoever fills in ground-truth labels per proposal.md §5.1.

- [ ] **Step 1: Create `eval/queries.yaml`**

```yaml
# Fixed query set for the stage 1 vs 2 vs 3 comparison (proposal.md §5).
#
# Schema per entry:
#   id: short stable identifier, used in results/ output
#   text: the query text
#   ambiguous: true for the deliberately ambiguous queries (§2.3), used to
#     compute the "accuracy on ambiguous subset" metric
#   ground_truth_chunk_ids: manually labeled once the corpus is indexed and
#     chunk ids are known (§5.1) — deliberately left empty here, since it
#     depends on corpus content that doesn't exist yet in this repo.
queries:
  - id: q01
    text: "Which language introduced garbage collection first?"
    ambiguous: true
    ground_truth_chunk_ids: []
```

- [ ] **Step 2: Verify it parses**

```bash
uv run python -c "import yaml; print(yaml.safe_load(open('eval/queries.yaml'))['queries'][0]['id'])"
```

Expected: `q01`.

- [ ] **Step 3: Stage for review**

```bash
git add eval/queries.yaml
```

---

### Task 9: Notebook Skeletons

**Files:**
- Create: `notebooks/01_stage1_naive.ipynb`
- Create: `notebooks/02_stage2_rerank.ipynb`
- Create: `notebooks/03_stage3_agentic.ipynb`
- Create: `notebooks/04_comparison.ipynb`

**Interfaces:**
- Consumes: `ragdemo.config.settings` (Task 2), `ragdemo.pipeline.run_stage1/2/3` (Task 6) — imported to prove the live-demo notebooks and the reusable library stay wired together; real stage calls are added once concrete implementations exist.
- Produces: nothing consumed elsewhere in this plan.

- [ ] **Step 1: Create `notebooks/01_stage1_naive.ipynb`**

```json
{
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": ["# Stage 1: Naive Retrieval\n", "\n", "Live-coded walkthrough for proposal.md §4. Calls `ragdemo.pipeline.run_stage1`; run cells in order during the presentation."]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": ["from ragdemo import config\n", "from ragdemo.pipeline import run_stage1\n", "\n", "# Real Retriever/Generator implementations land in a follow-up plan;\n", "# this cell just proves the notebook and the library are wired together.\n", "config.settings"]
  }
 ],
 "metadata": {
  "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
  "language_info": {"name": "python", "version": "3.11"}
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
```

- [ ] **Step 2: Create `notebooks/02_stage2_rerank.ipynb`**

Same structure as Step 1, with the markdown cell reading `# Stage 2: Cross-Encoder Re-Ranking` (and the paragraph referencing `run_stage2`) and the code cell importing `run_stage2` instead of `run_stage1`.

- [ ] **Step 3: Create `notebooks/03_stage3_agentic.ipynb`**

Same structure, markdown cell `# Stage 3: Agentic Query Rewriting`, code cell importing `run_stage3`.

- [ ] **Step 4: Create `notebooks/04_comparison.ipynb`**

```json
{
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": ["# Stage Comparison\n", "\n", "Aggregates results/ into the comparison table and ambiguous-query bar chart described in proposal.md §5.2. Populated once `ragdemo eval` has real stage implementations to run."]
  },
  {
   "cell_type": "code",
   "execution_count": null,
   "metadata": {},
   "outputs": [],
   "source": ["from ragdemo import config\n", "\n", "config.settings.results_dir"]
  }
 ],
 "metadata": {
  "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
  "language_info": {"name": "python", "version": "3.11"}
 },
 "nbformat": 4,
 "nbformat_minor": 5
}
```

- [ ] **Step 5: Verify all four notebooks execute cleanly**

```bash
uv run jupyter execute notebooks/01_stage1_naive.ipynb notebooks/02_stage2_rerank.ipynb notebooks/03_stage3_agentic.ipynb notebooks/04_comparison.ipynb
```

Expected: all four run with no errors (each only imports `ragdemo` and reads `config.settings`, neither of which touches the unimplemented stubs).

- [ ] **Step 6: Stage for review**

```bash
git add notebooks/01_stage1_naive.ipynb notebooks/02_stage2_rerank.ipynb notebooks/03_stage3_agentic.ipynb notebooks/04_comparison.ipynb
```

---

### Task 10: README

**Files:**
- Create: `README.md`

**Interfaces:**
- Consumes: nothing (documentation only).
- Produces: the repo's entry-point documentation for a human reader.

- [ ] **Step 1: Create `README.md`**

```markdown
# MLPresentationRAG

Naive retrieval vs. cross-encoder reranking vs. agentic query rewriting,
compared scientifically on a "History of Programming Languages" corpus.
See `proposal.md` for the full presentation plan and methodology, and
`docs/superpowers/specs/2026-07-19-project-structure-design.md` for the
structural decisions behind this layout.

## Status

Structure scaffolded; pipeline algorithms (corpus acquisition, chunking,
embedding, retrieval, reranking, rewriting, generation) are stubbed with
`NotImplementedError` pending a follow-up implementation plan.

## Setup

```bash
python -m pip install uv
uv sync
```

Requires a local [Ollama](https://ollama.com) server with the models
named in `src/ragdemo/config.py` pulled (`ollama pull nomic-embed-text`,
etc.) once the pipeline algorithms are implemented.

## Usage

- `uv run ragdemo eval` — run the batch comparison harness over
  `eval/queries.yaml` and write `results/` (not yet implemented).
- `uv run jupyter lab notebooks/` — open the live-coded stage-by-stage
  walkthrough notebooks.

## Testing

```bash
uv run pytest                          # unit tests (fast, no models needed)
uv run pytest -m integration           # integration tests (slow, needs Ollama running)
```

## Layout

- `src/ragdemo/` — the reusable library; both the CLI and the notebooks
  import from here, so there is exactly one implementation of each stage.
- `corpus/` — committed source documents.
- `data/` — gitignored, rebuilt from `corpus/` (embeddings cache, ChromaDB index).
- `eval/queries.yaml` — fixed query set + ground-truth chunk ids for the comparison.
- `results/` — comparison table + charts produced by the eval harness.
- `notebooks/` — live-coded presentation walkthrough.
- `tests/unit/` — fast tests with model calls faked; `tests/integration/` — slow, real-model tests.
```

- [ ] **Step 2: Stage for review**

```bash
git add README.md
```

---

### Task 11: Final Verification

**Files:** none (verification only).

**Interfaces:** none.

- [ ] **Step 1: Run the full unit test suite**

```bash
uv run pytest -v
```

Expected: all tests from Tasks 2-7 pass (config, metrics, stage stubs, upstream stubs, pipeline, cli); no `integration`-marked tests run by default.

- [ ] **Step 2: Run lint**

```bash
uv run ruff check src tests
```

Expected: no errors. Fix any reported issues before proceeding.

- [ ] **Step 3: Verify the CLI entry point is installed**

```bash
uv run ragdemo --help
```

Expected: prints the `ragdemo` group help text listing the `eval` command.

- [ ] **Step 4: Confirm final git status**

```bash
git status
```

Expected: every file created in Tasks 1-10 is staged (`A` or `AM`), nothing committed. Report the status to the user — do not commit or push.

---

## Self-Review Notes

- **Spec coverage:** every decision in `2026-07-19-project-structure-design.md` maps to a task — uv/pyproject (Task 1), src-layout (all tasks), CLI+notebooks (Tasks 7, 9), data/corpus/results split (Tasks 1, 8), config module (Task 2), stage composition (Tasks 4, 6), pytest unit/integration split (Tasks 2-7 unit; `tests/integration/` reserved, empty until real implementations exist), docstrings+README (all tasks, Task 10).
- **Placeholder scan:** no TBD/TODO markers; every stub explicitly raises `NotImplementedError` with a message, which is a real, testable behavior, not a placeholder.
- **Type consistency:** `Chunk` is defined once in `retrieval.py` and imported by `reranking.py`/`generation.py`/`pipeline.py`/tests, never redefined. `QueryLog`/`timer` defined once in `metrics.py`. Function signatures in Task 6's `pipeline.py` match the Protocols defined in Task 4 exactly (`retrieve(query, k)`, `rerank(query, candidates, k)`, `rewrite(query)`, `generate(query, context)`).
