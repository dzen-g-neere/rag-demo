# MLPresentationRAG

Naive retrieval vs. cross-encoder reranking vs. agentic query rewriting,
compared scientifically on a "History of Programming Languages" corpus.
See `proposal.md` for the full presentation plan and methodology.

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
