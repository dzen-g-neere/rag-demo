# MLPresentationRAG

A local, fully offline RAG pipeline that **scientifically compares three retrieval
strategies** on a "History of Programming Languages" corpus:

1. **Naive retrieval** — embed the query, top-k cosine similarity search, straight to the LLM.
2. **Cross-encoder re-ranking** — over-fetch candidates, rescore them with a cross-encoder, then generate.
3. **Agentic query rewriting** — an LLM rewrites the (possibly ambiguous or false-premise) query
   before re-running the reranking pipeline, with one bounded self-correction retry if the
   first answer reports insufficient context.

All three stages share one implementation (`src/ragdemo/pipeline.py` composes them from the
same retrieval/reranking/rewriting/generation modules) and are evaluated on the same fixed query
set, so the comparison is apples-to-apples. See `proposal.md` for the full methodology this
project implements, and `docs/superpowers/specs/` for the structural and algorithmic design
decisions behind the code.

## Model stack

Everything runs locally via [Ollama](https://ollama.com) — no cloud API calls in the pipeline
itself. Model names are one place to change (`src/ragdemo/config.py`):

| Role | Model | Served by |
|---|---|---|
| Embedding | `nomic-embed-text` | Ollama |
| Cross-encoder reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | sentence-transformers (local, CPU-fine) |
| Generation + query rewriting | `llama3.1:8b` | Ollama |

## Setup

```bash
python -m pip install uv
uv sync
```

Then install [Ollama](https://ollama.com) and pull the two models it serves:

```bash
ollama pull nomic-embed-text
ollama pull llama3.1:8b
```

Ollama must be running (`ollama serve`, or the background service on Windows/macOS) before
any command below that touches embedding, generation, or query rewriting.

## The corpus is already populated

`corpus/` already contains 24 fetched Wikipedia articles (Fortran, COBOL, Lisp, C, Smalltalk,
Python, Java, JavaScript, Rust, Go, ALGOL, Prolog, Erlang, BASIC, Pascal, Ada, Perl, Ruby, PHP,
Haskell, Scheme, Simula, SQL, plus a general history overview) — **you don't need to fetch
anything to run the pipeline**; it's committed for reproducibility, same as the fixed
`eval/queries.yaml` query set (12 queries, 5 deliberately ambiguous/false-premise, with
hand-labeled ground-truth chunk ids). Re-fetching or adding topics is only needed if you want to
extend the corpus (see `ragdemo fetch` below).

**Wikipedia licensing**: article text is CC BY-SA 4.0 (Wikipedia's license). Every fetched file
gets an attribution footer (source URL + license notice) appended automatically — see the bottom
of any `corpus/*.md` file. If you fetch more articles or redistribute this repo, that attribution
requirement travels with the content; don't strip the footers.

## Usage

```bash
# (Re)build the ChromaDB vector index from corpus/ — needed once, and again after
# fetching new articles or changing chunk_size_tokens/chunk_overlap_tokens in config.py.
uv run ragdemo index

# Run the full 3-stage comparison over eval/queries.yaml, write results/
uv run ragdemo eval

# Try an ad-hoc query interactively (e.g. live during a talk) — no queries.yaml needed
uv run ragdemo query "Why is JavaScript named after Java?"
uv run ragdemo query "Why is JavaScript named after Java?" --stage stage3          # one stage only
uv run ragdemo query "Why is JavaScript named after Java?" --stage stage1 --stage stage3
uv run ragdemo query "Why is JavaScript named after Java?" --stats                 # + retrieved chunk ids, latencies, LLM call count, rewrite trace

# Print every corpus chunk's ID + text (for hand-labeling eval/queries.yaml's ground truth)
uv run ragdemo chunks

# Fetch more Wikipedia articles into corpus/ (only needed to extend the corpus)
uv run ragdemo fetch "Kotlin (programming language)" "Swift (programming language)"
```

Run `uv run ragdemo --help` or `uv run ragdemo <command> --help` for the full flag reference.

**Fetching more articles**: Wikipedia's API policy requires a User-Agent that identifies the
client and gives a contact point. The shipped default has no email in it, so before running
`ragdemo fetch` set your own:

```bash
export RAGDEMO_WIKIPEDIA_USER_AGENT="ragdemo/0.1 (contact: you@example.com)"
```

(You don't need this to run `ragdemo index`/`query`/`eval` against the already-committed corpus.)

### `ragdemo eval` output

Writes to `results/`:
- `per_query_log.csv` — one row per query × stage: retrieved chunk ids, the rewritten query
  (and, if stage 3 retried, both the first and final rewrite attempts), latencies, LLM call
  count, whether a retry fired, `recall_at_k`/`mrr`, and **blank `faithfulness`/`accuracy`
  columns for you to fill in by hand** (`Y`/`N` — deliberately not auto-scored; see
  `docs/superpowers/specs/2026-07-20-pipeline-algorithms-design.md` for why).
- `comparison.csv` — the above averaged per stage.
- `ambiguous_accuracy.png` — a bar chart of **retrieval recall@k on the ambiguous query
  subset**, honestly labeled as a retrieval-hit-rate proxy, not judged answer accuracy.

Before a fresh `ragdemo eval` run overwrites these, consider archiving the previous set:
`results/past_results/<timestamp>/` is a plain copy-and-keep convention used in this repo
(see existing snapshots there) — nothing automatic, just `cp results/*.csv results/*.png
results/past_results/<timestamp>/` first if you want to keep a comparison.

## Testing

```bash
uv run pytest                          # unit tests (fast, no models needed — chats/embeddings/rerank faked)
uv run pytest -m integration           # integration tests (slow, real network + real Ollama required)
```

## Layout

- `src/ragdemo/` — the library. `ollama_client.py` is the only module that talks to the Ollama
  SDK directly; `corpus.py`/`chunking.py`/`embedding.py`/`index.py` are the upstream one-time
  prep steps; `retrieval.py`/`reranking.py`/`rewriting.py`/`generation.py` are the per-stage
  building blocks; `pipeline.py` composes them into `run_stage1/2/3`; `cli.py` is the entry point.
- `corpus/` — committed source documents (see above).
- `data/` — gitignored, rebuilt from `corpus/` via `ragdemo index` (ChromaDB persisted index).
- `eval/queries.yaml` — the fixed query set + ground-truth chunk ids for the comparison.
- `results/` — comparison table + charts from `ragdemo eval`; `results/past_results/` — archived
  prior runs.
- `notebooks/` — live-coded stage-by-stage walkthrough notebooks.
- `tests/unit/` — fast tests, model calls faked; `tests/integration/` — slow, real-model tests.
