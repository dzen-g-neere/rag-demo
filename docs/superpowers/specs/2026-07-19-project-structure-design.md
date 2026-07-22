# Project Structure Design

**Date:** 2026-07-19
**Status:** Approved
**Scope:** Directory layout, tooling, and documentation conventions for implementing `proposal.md`. Does not cover pipeline algorithm details (chunking parameters, prompt design, metric formulas) — those are implementation decisions, not structural ones.

## Context

The repository currently contains only `proposal.md` (the spec), `CLAUDE.md` (agent operating rules), and IDE/venv scaffolding — no code exists yet. This design establishes the directory structure, tooling, and conventions the implementation plan will build against, per the goals already recorded in `CLAUDE.md`: extendable, understandable, best-practice Python structure.

## Decisions

### Dependency & environment management
**uv + pyproject.toml.** Single source of build/dependency metadata, fast resolver, lockfile (`uv.lock`) for reproducibility. Replaces the currently-empty `.venv`.

### Package layout
**src-layout**: importable code lives under `src/ragdemo/`, kept separate from `corpus/`, `tests/`, `notebooks/`, etc. at the repo root. Avoids accidental imports from the working directory instead of the installed package.

### Demo interface
**Both CLI and notebooks**, because the proposal has two distinct needs that don't share one interface well:
- The **batch evaluation harness** (proposal §5) must run all three stages over the same fixed query set unattended and reproducibly → a CLI command (`python -m ragdemo eval`).
- The **live-coded walkthrough** (proposal §7) needs incremental, narrated reveal of intermediate output (retrieved chunks, scores, rewritten query, answer) cell-by-cell in front of an audience → notebooks.

Both call the same underlying `src/ragdemo` functions — no logic is duplicated between them.

### Data & artifacts
- `corpus/` (raw source documents, `.md`) is **committed** — per proposal §2.2, versioning the corpus is deliberate, and it doubles as inspectable ground truth during the demo.
- `data/` (embeddings cache, ChromaDB persisted index) is **gitignored** — fully reproducible from `corpus/` via the indexing step in seconds; committing binary index files would just bloat the repo.
- `results/` (comparison tables, charts produced by the eval harness) is **committed** — these are the proposal §7 deliverables, small text/image files, and having them in the repo means the presentation artifacts don't depend on re-running the full pipeline.
- `eval/queries.yaml` holds the fixed 10-15 test queries and manually-labeled ground-truth chunk ids (§5.1), committed.

### Configuration
**Single config module** (`src/ragdemo/config.py`): one settings object holding model names, quantization choice, `k` values, chunk size, and file paths. Imported by both the CLI and the notebooks so there is exactly one place to change e.g. `k=5→7` or swap Qwen for Llama, instead of hunting through per-stage constants.

### Pipeline architecture
Each of the three stages is a **composition of small, swappable modules**, not a standalone copy:
- `retrieval.py` — top-k cosine similarity retriever
- `reranking.py` — cross-encoder rescoring
- `rewriting.py` — agentic query rewriting (stage 3 only)
- `generation.py` — LLM answer generation
- `embedding.py`, `index.py`, `chunking.py`, `corpus.py` — shared upstream steps
- `pipeline.py` — assembles stage1 = retrieval→generation, stage2 = retrieval→reranking→generation, stage3 = rewriting→stage2
- `metrics.py` — Recall@k, MRR, latency, LLM call count, faithfulness, logging; hooks into any stage's intermediate output without the stage modules knowing about logging

This keeps the comparison harness working against one consistent interface across all three stages, and lets a future 4th stage or alternate model reuse existing modules instead of forking them.

### Testing
**pytest**, split into:
- `tests/unit/` — fast, deterministic, model calls mocked/faked (chunking logic, metrics math, pipeline wiring)
- `tests/integration/` — pytest-marked (e.g. `@pytest.mark.integration`), hits real Ollama models for true end-to-end checks; run manually rather than on every save, since it's slow and requires models pulled locally

### Documentation
- **Root `README.md`**: setup instructions, architecture overview, how to run each stage and the eval harness.
- **Docstrings on every public module, class, and function**: concise (1-3 lines) purpose/args/returns; longer only where the *why* isn't obvious (e.g. `metrics.py`'s formulas, or why stage 3 rewrites before reranking).
- **No inline comments** narrating what a line of code does — well-named code covers that; comments are reserved for non-obvious rationale, consistent with `CLAUDE.md`'s existing guidance to favor clarity over cleverness.
- No generated docs site (MkDocs/Sphinx) — out of scope for this project's size and timeline.

## Directory layout

```
MLPresentationRAG/
├── CLAUDE.md, proposal.md, README.md
├── pyproject.toml, uv.lock
├── .gitignore
├── corpus/                       # raw source docs — committed
│   ├── *.md
│   └── ambiguous/                # hand-written niche-language docs (§2.1/2.3)
├── data/                         # generated — gitignored, rebuilt from corpus/
│   └── chroma/
├── eval/
│   └── queries.yaml               # fixed queries + ground-truth chunk ids
├── results/                      # eval output: comparison table + charts — committed
├── notebooks/
│   ├── 01_stage1_naive.ipynb
│   ├── 02_stage2_rerank.ipynb
│   ├── 03_stage3_agentic.ipynb
│   └── 04_comparison.ipynb
├── src/ragdemo/
│   ├── config.py
│   ├── corpus.py
│   ├── chunking.py
│   ├── embedding.py
│   ├── index.py
│   ├── retrieval.py
│   ├── reranking.py
│   ├── rewriting.py
│   ├── generation.py
│   ├── pipeline.py
│   ├── metrics.py
│   └── cli.py
└── tests/
    ├── unit/
    └── integration/
```

## Out of scope

- Exact chunking parameters, prompts, and metric implementations (implementation-plan level, not structural).
- CI/CD, packaging/distribution, or deployment — this is a local presentation demo, not a shipped package.
- Generated docs site.

## Operating constraints (carried over from CLAUDE.md)

No `git commit` and no PR creation are to be performed by Claude Code in this repository; this applies to this design doc and all subsequent implementation work.
