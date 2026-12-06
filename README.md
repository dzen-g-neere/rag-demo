# Naive vs. Reranked vs. Agentic RAG: a measured comparison

[![tests](https://github.com/dzen-g-neere/rag-demo/actions/workflows/tests.yml/badge.svg)](https://github.com/dzen-g-neere/rag-demo/actions/workflows/tests.yml)
![python](https://img.shields.io/badge/python-3.11%2B-blue)
![offline](https://img.shields.io/badge/runs-100%25%20local%20%2F%20offline-success)
[![license](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)

A local, fully offline RAG pipeline that runs **three retrieval strategies** over the same
"History of Programming Languages" corpus and the same fixed query set, and measures each one.
It has 70+ automated tests in two tiers: a fast tier with every model faked, and a tier against the real local models.

## 🎤 Presentation

<a href="docs/presentation.pdf"><img src="docs/slides/01-title.png" alt="Title slide: Naive Retrieval vs. Cross-Encoder Reranking vs. Agentic RAG" width="720"></a>

**[▶ Open the full 14-slide deck (PDF)](docs/presentation.pdf)**. It covers motivation, architecture, test
strategy, methodology, results, two case studies and limitations.

| Architecture | Results | Case study |
|:---:|:---:|:---:|
| [<img src="docs/slides/03-architecture.png" width="260">](docs/presentation.pdf) | [<img src="docs/slides/09-results.png" width="260">](docs/presentation.pdf) | [<img src="docs/slides/10-case-study.png" width="260">](docs/presentation.pdf) |

## Results at a glance

12 fixed queries: 7 plain lookups, plus 5 that are deliberately ambiguous or rest on a false premise.
Ground-truth chunk ids were labeled by hand. Source: [`results/comparison.csv`](results/comparison.csv).

| Stage | Recall@5 | MRR | Avg. LLM calls |
|---|---:|---:|---:|
| 1 · Naive top-k | 0.833 | **0.806** | 1.00 |
| 2 · Cross-encoder rerank | 0.833 | 0.632 | 1.00 |
| 3 · Agentic rewrite (+1 bounded retry) | **0.875** | 0.639 | 2.17 |

Agentic rewriting recovers queries that naive retrieval misses. For example, *"Java vs snake named language"*
returns zero Python chunks in stages 1–2; stage 3 rewrites it and answers correctly. The cost is about
twice as many LLM calls. Reranking does not raise MRR: recall and ranking quality measure different
things. [`notebooks/04_comparison.ipynb`](notebooks/04_comparison.ipynb) breaks the numbers down further.

## How it works

```mermaid
flowchart LR
    Q[query] --> RW["LLM rewrite<br/>(stage 3 only)"]
    Q --> R
    RW --> R["retrieve top-k<br/>ChromaDB + nomic-embed-text"]
    R -->|stage 1: top 5| G["generate<br/>llama3.1:8b"]
    R -->|stages 2-3: top 20| X["cross-encoder rerank<br/>ms-marco-MiniLM"]
    X -->|best 5| G
    G -->|"stage 3: 'INSUFFICIENT CONTEXT'<br/>→ rewrite again, once"| RW
```

1. **Naive retrieval:** embed the query, take the top-k by cosine similarity, and pass them straight to the LLM.
2. **Cross-encoder re-ranking:** fetch more candidates (20), rescore each against the query with a cross-encoder, and keep the best 5.
3. **Agentic query rewriting:** the LLM rewrites the (possibly ambiguous or false-premise) query, then stage 2 runs on the rewrite.
   If the answer reports insufficient context, the query is rewritten once more from a different angle and the search is retried.

All three stages are built from the **same modules**. `src/ragdemo/pipeline.py` combines
`retrieval`, `reranking`, `rewriting` and `generation` differently for each stage, so the comparison is like for like.
See [`proposal.md`](proposal.md) for the methodology and [`docs/superpowers/specs/`](docs/superpowers/specs/)
for the design decisions.

## 🧪 Testing & quality

Testing shaped the architecture from the start. Retrieval, reranking, rewriting, generation and metrics were
written **test-first** (a failing test before the minimal implementation that passes it), and the code is structured so that each
expensive dependency (LLM, embedding model, cross-encoder, vector DB, Wikipedia) can be replaced by a fake.

### Two test tiers, separated by cost

| Tier | Command | What it exercises | Needs | Runtime |
|---|---|---|---|---|
| **Fast** (default) | `uv run pytest` | 64 tests: all pipeline logic, CLI, metrics, error handling, plus a notebook smoke test | nothing (models faked) | ~10 s |
| **Integration** | `uv run pytest -m integration` | 9 tests: real Ollama embedding/generation/rewriting, real cross-encoder, real Wikipedia fetch, end-to-end index→retrieve, all stage notebooks executed | Ollama + models, network | minutes |

The split is set once in `pyproject.toml` (`addopts = "-m 'not integration'"`), so a plain
`pytest` never needs a GPU or a running model server. That keeps the fast tier usable in CI and
before every edit.

### Designed for testability

- **Interfaces are `typing.Protocol`s.** `Retriever`, `Reranker`, `QueryRewriter` and `Generator`
  are structural interfaces, so tests pass small fake classes into `run_stage1/2/3` with no mocking
  framework (`tests/unit/test_pipeline.py`).
- **One boundary module talks to Ollama.** `ollama_client.py` is the only file that imports the SDK.
  It turns connection failures and missing models into one `OllamaUnavailableError` with a fix-it message.
  Those error paths are unit-tested with a fake client (`tests/unit/test_ollama_client.py`).
- **Deterministic vectors for vector-DB tests.** Index/retrieval tests run a *real* ChromaDB in
  `tmp_path` with hand-picked 2-D embeddings, so nearest-neighbour results are exact and repeatable
  (`tests/unit/test_index_and_retrieval.py`).
- **Lazy model loading.** `CrossEncoderReranker` loads weights only on first use and accepts an injected model,
  so constructing one in a test downloads nothing.
- **CLI tested through `click.testing.CliRunner`**, with the stage classes monkeypatched. `eval` is
  checked end to end, down to the CSV files it writes (`tests/unit/test_cli.py`).

### What's covered

| Area | Tests | Highlights |
|---|---:|---|
| Pipeline composition (`pipeline.py`) | 10 | stage 3 retries **exactly once**, sums latency across attempts, reports the right stage label and LLM-call count |
| CLI (`cli.py`) | 16 | every command; `--stage`/`--stats` flags; empty-corpus and missing-query-file errors |
| Ollama boundary (`ollama_client.py`) | 8 | error translation; low-thinking-effort request with fallback for models that don't support it |
| Metrics (`metrics.py`) | 6 | Recall@k / MRR edge cases (no hits, empty ground truth), timer |
| Index + retrieval | 4 | real ChromaDB persistence, idempotent rebuild, clear error when no index exists |
| Config, corpus, chunking, embedding, reranking, rewriting, generation | 19 | env-var overrides, Wikipedia disambiguation skip, chunk overlap, `nomic-embed-text` task prefixes, prompt contracts |
| Notebooks (`tests/notebooks/`) | 1 + 3 | executes each notebook top to bottom; the comparison notebook also **recomputes every logged metric** from the raw retrieved ids |

### Continuous integration

[`.github/workflows/tests.yml`](.github/workflows/tests.yml) runs `ruff check` and the fast tier on
every push and PR, from the locked environment (`uv sync --locked`). The integration tier needs
local models and an 8 GB GPU, so it is run by hand before results are regenerated.

```bash
uv run pytest                                   # fast tier
uv run pytest -m integration                    # real models (Ollama must be running)
uv run pytest tests/unit/test_pipeline.py -v    # a single module
uv run ruff check .                             # lint (src, tests and notebooks)
```

## Quickstart

```bash
python -m pip install uv
uv sync                       # creates .venv from uv.lock (incl. pytest, ruff, jupyter)
uv run pytest                 # works right away: no models needed
```

To run the pipeline itself, install [Ollama](https://ollama.com) and pull the two models it serves:

```bash
ollama pull nomic-embed-text
ollama pull llama3.1:8b
uv run ragdemo index                                              # build the vector index (once)
uv run ragdemo query "Why is JavaScript named after Java?" --stats
```

Ollama must be running (`ollama serve`, or the background service on Windows/macOS) for anything
that embeds, generates or rewrites.

## Notebooks

```bash
uv run jupyter lab notebooks/
```

| Notebook | Shows | Needs Ollama? |
|---|---|:---:|
| [`01_stage1_naive`](notebooks/01_stage1_naive.ipynb) | chunking → embedding → top-k retrieval → answer. **Builds the index if it's missing** | yes |
| [`02_stage2_rerank`](notebooks/02_stage2_rerank.ipynb) | the same query before and after cross-encoder reranking, side by side | yes |
| [`03_stage3_agentic`](notebooks/03_stage3_agentic.ipynb) | the LLM's rewrite, stage 1 vs. stage 3 on a vague query, and the retry trace | yes |
| [`04_comparison`](notebooks/04_comparison.ipynb) | charts and tables from the committed eval results; re-checks every metric | **no** |

The notebooks are committed with their outputs, so you can read them on GitHub without running them.
Run 01 first on a fresh clone, because it builds the index that 02 and 03 use.

## Model stack

Everything runs locally. There are no cloud API calls in the pipeline. Model names are set in one place,
`src/ragdemo/config.py`:

| Role | Model | Served by |
|---|---|---|
| Embedding | `nomic-embed-text` | Ollama |
| Cross-encoder reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | sentence-transformers (local, runs fine on CPU) |
| Generation + query rewriting | `llama3.1:8b` | Ollama |

Target hardware: a consumer GPU with 8 GB of VRAM (developed on an RTX 5060).

## CLI reference

```bash
uv run ragdemo index        # (re)build the ChromaDB index from corpus/
uv run ragdemo eval         # run all 3 stages over eval/queries.yaml, write results/
uv run ragdemo query "Why is JavaScript named after Java?"                      # all stages
uv run ragdemo query "Why is JavaScript named after Java?" --stage stage3       # one stage
uv run ragdemo query "Why is JavaScript named after Java?" --stage stage1 --stage stage3
uv run ragdemo query "Why is JavaScript named after Java?" --stats              # + chunk ids, latencies, LLM calls, rewrite trace
uv run ragdemo chunks       # print every chunk id + text (for hand-labeling ground truth)
uv run ragdemo fetch "Kotlin (programming language)"   # add Wikipedia articles to corpus/
```

Run `uv run ragdemo --help` or `uv run ragdemo <command> --help` for every flag.

Rebuild the index after fetching new articles or changing `chunk_size_tokens`/`chunk_overlap_tokens`.
Changing the chunk settings also shifts chunk ids, so re-check the labels in `eval/queries.yaml`.

**Fetching more articles:** Wikipedia's API policy requires a User-Agent that identifies the client
and gives a contact point. The shipped default contains no email, so set your own first:

```bash
export RAGDEMO_WIKIPEDIA_USER_AGENT="ragdemo/0.1 (contact: you@example.com)"
```

### `ragdemo eval` output

Writes to `results/`:
- `per_query_log.csv`: one row per query × stage. It holds the retrieved chunk ids, the rewritten query (with
  both attempts if stage 3 retried), latencies, LLM call count, whether a retry fired, and `recall_at_k`/`mrr`.
  The **`faithfulness`/`accuracy` columns are left blank for hand grading** (`Y`/`N`). They are deliberately
  not auto-scored; see `docs/superpowers/specs/2026-07-20-pipeline-algorithms-design.md`.
- `comparison.csv`: the above, averaged per stage.
- `ambiguous_accuracy.png`: retrieval recall@k on the ambiguous subset. It is labeled as a
  retrieval-hit-rate proxy, not judged answer accuracy.

A new run overwrites these files. To keep a run, copy it to `results/past_results/<timestamp>/` first.

## Corpus & licensing

`corpus/` holds 24 Wikipedia articles: Fortran, COBOL, Lisp, C, Smalltalk, Python, Java, JavaScript, Rust,
Go, ALGOL, Prolog, Erlang, BASIC, Pascal, Ada, Perl, Ruby, PHP, Haskell, Scheme, Simula, SQL, plus a
general history overview. They are committed for reproducibility, so nothing needs to be fetched to run the pipeline.

The code is MIT-licensed (see [`LICENSE`](LICENSE)). The `corpus/` text is licensed separately under
**CC BY-SA 4.0** (Wikipedia's license). Every fetched file gets an attribution footer (source URL +
license notice). If you redistribute the corpus, keep the footers.

## Layout

```
src/ragdemo/        the library
  ollama_client.py    the only module that talks to the Ollama SDK
  corpus.py, chunking.py, embedding.py, index.py      one-time prep
  retrieval.py, reranking.py, rewriting.py, generation.py   per-stage building blocks
  pipeline.py         combines them into run_stage1 / run_stage2 / run_stage3
  metrics.py          Recall@k, MRR, timing, per-query log record
  cli.py              `ragdemo` entry point
tests/unit/         fast tier, models faked
tests/integration/  real models / network (pytest -m integration)
tests/notebooks/    executes the walkthrough notebooks
notebooks/          stage-by-stage walkthroughs + results comparison
eval/queries.yaml   fixed query set + hand-labeled ground-truth chunk ids
results/            output of `ragdemo eval` (past_results/ = archived runs)
corpus/             committed source documents
data/               gitignored; the ChromaDB index, rebuilt by `ragdemo index`
docs/               presentation, design specs and implementation plans
```
