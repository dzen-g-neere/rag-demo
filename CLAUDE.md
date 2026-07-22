# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project status

Pre-implementation. The repository currently contains only `proposal.md` (the spec) and IDE/venv scaffolding — no application code, dependency manifest, or tooling exists yet. `proposal.md` is the authoritative source for scope, model choices, and methodology; treat it as the spec to implement against, not background reading.

## Operating rules (non-negotiable)

- **Never run `git commit`.** Leave the working tree with staged/unstaged changes for the user to review and commit themselves.
- **Never create a pull request** (no `gh pr create` or equivalent).
- Editing, creating, deleting, and running code is expected and encouraged — implement, test, and iterate freely. Only the commit and the final sign-off are reserved for the user.

## What this project is

A local, offline RAG pipeline that implements and scientifically compares three retrieval strategies over a "History of Programming Languages" corpus:

1. **Naive retrieval** — embed + top-k cosine similarity search, straight to the LLM.
2. **Cross-encoder re-ranking** — over-fetch candidates, rescore with a cross-encoder, then generate.
3. **Agentic query rewriting** — LLM rewrites/decomposes ambiguous queries before re-running stage 2.

All three stages run against the same fixed query set and are scored on Recall@k, MRR, latency, LLM call count, faithfulness, and accuracy on a deliberately ambiguous query subset (see `proposal.md` §5 for exact metric definitions and §2.3 for why ambiguous queries exist in the corpus).

Everything must run fully offline on the target hardware (RTX 5060, 8GB VRAM) via Ollama — no cloud API calls in the pipeline itself. Model stack, VRAM budgets, and corpus acquisition method are specified in `proposal.md` §3 and §2; don't substitute models/services without checking that constraint.

## Architecture guidance for implementation

Because the three stages share most of their pipeline (stage 2 is stage 1 + re-ranking; stage 3 is stage 2 + a rewriting step in front), structure the code so later stages compose earlier ones instead of duplicating them — e.g. a common retriever/reranker/generator interface that each stage assembles differently, rather than three parallel copy-pasted scripts. This keeps the comparison harness (which must run all three stages over the same queries and log comparable data) working against one interface instead of three bespoke ones.

Keep the following concerns separately testable, since the evaluation methodology (proposal.md §5) depends on inspecting each stage's intermediate output (retrieved chunk IDs, similarity/rerank scores, rewritten queries):
- corpus acquisition/cleaning
- chunking + embedding + indexing
- retrieval and re-ranking
- generation
- the metrics/logging harness that drives the comparison

Favor clarity and small, well-named modules over cleverness — this pipeline will be read and extended (e.g. swapping in the Llama 3.3 fallback model per §5.3, or adding a fourth stage) more than it will be optimized.

## Commands

No build/lint/test tooling exists yet. Once a dependency manifest and test setup are added, record the actual commands here (env setup, running each pipeline stage, running the eval harness) — don't leave this section stale.
