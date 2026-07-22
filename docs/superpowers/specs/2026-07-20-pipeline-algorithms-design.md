# Pipeline Algorithms Design

**Date:** 2026-07-20
**Status:** Approved
**Scope:** Real implementations for the `NotImplementedError` stubs scaffolded by `docs/superpowers/plans/2026-07-19-project-structure.md`: `corpus.py`, `chunking.py`, `embedding.py`, `index.py`, `retrieval.py`, `reranking.py`, `rewriting.py`, `generation.py`, and wiring `cli.py`'s `eval` command (plus a new `index` command). Does not cover actually running these against the real corpus/Ollama, authoring the ambiguous-language documents, labeling ground truth, or producing real `results/` output — that is follow-up work once this code exists and the user's local Ollama is available.

## Context

The project structure is scaffolded and staged (see `docs/superpowers/specs/2026-07-19-project-structure-design.md`): `src/ragdemo/` has `Protocol` interfaces and stub classes/functions, `pipeline.py` composes them into `run_stage1/2/3`, `config.py`/`metrics.py` are implemented, and `cli.py` has a stub `eval` command. This design fills in the actual algorithms behind every stub, per proposal.md's model stack and methodology (§3-§5). `pipeline.py`, `metrics.py`, and `config.py`'s existing fields are **not** changed by this design — only new `Settings` fields are added, additively.

The user has now installed Ollama and pulled the Qwen3.5-9B model locally, but real-model verification (integration tests, actually running `ragdemo index`/`eval`) is explicitly the user's follow-up step, not part of this implementation. This sandbox has no Ollama; it does have working network access and can run `sentence-transformers`/`chromadb` locally.

## Decisions

### Ollama client — single shared wrapper
New `src/ragdemo/ollama_client.py`: `embed(texts: list[str], model: str) -> list[list[float]]` and `chat(prompt: str, model: str) -> str`. Each constructs an `ollama.Client()` by default (overridable via an optional parameter, for test injection) and raises a clear `RuntimeError` on connection failure or a missing model (e.g. "Ollama model 'nomic-embed-text' not found — run `ollama pull nomic-embed-text`"). `embedding.py`, `generation.py`, and `rewriting.py` are thin adapters over these two calls — the actual Ollama SDK usage lives in exactly one file, and each of those three modules gets one fake-able seam for unit tests. No retry/backoff logic anywhere: this is a local, single-user demo tool, so a failed call should surface immediately with a clear message, not retry silently.

### `corpus.py` — `fetch_wikipedia_corpus(topics: list[str], output_dir: Path) -> list[Path]`
Uses the `wikipedia` PyPI package (proposal.md §2.2) — **new dependency**, added to `pyproject.toml`. For each topic: fetch the page, write `{output_dir}/{slugified-title}.md`. Catches `wikipedia.exceptions.DisambiguationError`/`PageError` per topic, `warnings.warn(...)` and skips rather than aborting the whole batch, and returns only the paths actually written.

### `chunking.py` — `chunk_document(text, chunk_size_tokens, overlap_tokens) -> list[str]`
Sliding window over `text.split()` (whitespace words as the token-size unit — no real tokenizer; at this corpus's scale the imprecision doesn't measurably affect retrieval quality, and it avoids an extra dependency). Windows of `chunk_size_tokens` words, stepping by `chunk_size_tokens - overlap_tokens`, rejoined with spaces. Doesn't respect sentence boundaries — plain and simple; overlap mitigates context loss at a mid-sentence cut.

### `embedding.py` — `embed_texts(texts, model, task="search_document") -> list[list[float]]`
Signature extended with `task: Literal["search_document", "search_query"] = "search_document"` (backward-compatible default). `nomic-embed-text` is trained with asymmetric task prefixes and using it unprefixed measurably hurts retrieval quality — this matters for a project whose point is credible Recall@k/MRR numbers. Prepends `"search_document: "` or `"search_query: "` to each text, then calls `ollama_client.embed`.

### `index.py` — `build_index(chunk_ids, chunk_texts, persist_dir) -> None`
`chromadb.PersistentClient(path=persist_dir)`, delete-then-recreate a fixed-name collection (new `Settings.chroma_collection_name: str = "ragdemo_chunks"` field, additive) configured for cosine space. Every call is a clean rebuild from `corpus/`, not an incremental upsert — matches the structural design doc's "fully reproducible from corpus/" framing. Embeds via `embedding.embed_texts(chunk_texts, settings.embedding_model, task="search_document")`.

### `retrieval.py` — `ChromaRetriever.retrieve(query, k) -> list[Chunk]`
Opens the same persisted collection (clear `RuntimeError` — "run `ragdemo index` first" — if it doesn't exist). Embeds the query with `task="search_query"`, queries Chroma, converts each result's cosine *distance* to a similarity *score* (`score = 1 - distance`) so higher-is-better holds consistently from retrieval through reranking.

### `reranking.py` — `CrossEncoderReranker.rerank(query, candidates, k) -> list[Chunk]`
Lazily constructs `sentence_transformers.CrossEncoder(settings.reranker_model)` on first use, cached on the instance. Accepts an optional `model=` constructor parameter so unit tests can inject a fake `.predict()` instead of downloading real weights. Scores all `(query, candidate.text)` pairs, sorts descending, returns top `k` `Chunk`s with `score` overwritten by the cross-encoder score.

### `rewriting.py` — `LLMQueryRewriter.rewrite(query) -> str`
Via `ollama_client.chat(prompt, settings.generation_model)`:
```
You are a search query clarifier for a knowledge base about the history of
programming languages. The user's query may be ambiguous or under-specified
for a similarity search. Rewrite it as a single, clearer, more specific
search query that would retrieve the most relevant passages. Do not answer
the query — output only the rewritten query text, with no explanation,
preamble, or quotation marks.

Original query: {query}

Rewritten query:
```
Response stripped of whitespace/quotes before returning.

### `generation.py` — `OllamaGenerator.generate(query, context) -> str`
Via `ollama_client.chat(prompt, settings.generation_model)`:
```
Answer the question using ONLY the information in the context below. If the
context does not contain enough information to answer, say so explicitly
instead of guessing.

Context:
{context_block}

Question: {query}

Answer:
```
`context_block` joins each chunk's text labeled with its id (traceability from answer back to source chunks in logs). The "answer only from context, say so if insufficient" instruction directly supports the (manually scored) faithfulness metric.

### `cli.py` — new `index` command, real `eval` command
- **`ragdemo index`**: globs `corpus_dir/**/*.md` (excluding `corpus/README.md`), chunks each doc via `chunking.chunk_document`, assigns ids `{doc-stem}-{i}`, calls `index.build_index(...)`. Prints a one-line summary.
- New `Settings.queries_path: Path` field (→ `eval/queries.yaml`), additive, same pattern as `corpus_dir`/`chroma_dir`/`results_dir`.
- **`ragdemo eval`**: constructs real `ChromaRetriever()`/`CrossEncoderReranker()`/`LLMQueryRewriter()`/`OllamaGenerator()` (zero-arg, reading module `settings`), runs `run_stage1/2/3` over every query in `queries.yaml`, computes `recall_at_k`/`mean_reciprocal_rank` per query per stage against `ground_truth_chunk_ids`.
- Writes `results/per_query_log.csv` (one row per query×stage: query, stage, retrieved_ids, rewritten_query, llm_call_count, latencies, answer, recall, mrr, plus **blank `faithfulness` and `accuracy` columns for manual grading**) and `results/comparison.csv` (aggregated per-stage averages: recall@k, MRR, latency, LLM calls).
- **Scientific-honesty decision:** proposal.md's "faithfulness" and "accuracy on ambiguous subset" metrics both require judging whether an answer is *correct*/*non-hallucinated* — that needs a human (or an LLM judge, which this design explicitly skips, per earlier decision) grading the generated text. `eval` cannot compute either automatically without overclaiming, so both stay blank/manual. However, `eval` still writes `results/ambiguous_accuracy.png` automatically, charting **retrieval recall@k on the ambiguous query subset** (stage1 vs 2 vs 3) — honestly labeled as a retrieval-hit-rate proxy, never as "answer accuracy," so nothing in the automated output overclaims what was actually measured.
- Errors (missing index, empty corpus, Ollama unreachable/model missing) are caught as `RuntimeError` at the CLI boundary and re-raised as `click.ClickException` for a clean one-line message; unexpected exceptions still propagate as real tracebacks.

### Testing
Splits the current combined `tests/unit/test_upstream_stubs.py` and `test_stage_stubs.py` into one test file per module — each module now has distinct real logic instead of being an interchangeable one-line stub, so grouping them together no longer reads well:
- `test_chunking.py`, `test_corpus.py` (monkeypatched `wikipedia.page`), `test_ollama_client.py` (fake client), `test_embedding.py` (fake `ollama_client.embed`, verifies prefixing), `test_index_and_retrieval.py` (real ephemeral `chromadb.PersistentClient` at `tmp_path` + fake deterministic embeddings — exercises build→query→score-conversion→top-k without Ollama), `test_reranking.py` (fake `.predict()`), `test_rewriting.py`/`test_generation.py` (fake `ollama_client.chat`), `test_cli.py` (monkeypatched stage classes, real `index`/`eval` flow against fakes).
- `tests/integration/` (`@pytest.mark.integration`, run manually, not on every save): real one-topic Wikipedia fetch (network only — **runnable in this sandbox**), real Ollama embed/chat, real cross-encoder load+score, real end-to-end `index`+`eval` on a tiny fixture corpus (all Ollama-dependent — **written here, executed by the user** after this implementation lands, since Ollama is set up on their machine but not in this sandbox).

## New dependencies

- `wikipedia` (corpus acquisition, proposal.md §2.2) — added to `pyproject.toml`.

## Out of scope

- Actually running `fetch_wikipedia_corpus` for real, writing the hand-authored ambiguous-language docs, labeling ground-truth chunk ids in `eval/queries.yaml`, running `ragdemo index`/`eval` for real, and any resulting `results/` content.
- Automated faithfulness or answer-accuracy judging (LLM-as-judge) — both stay manual/blank columns.
- Cross-model robustness check (proposal.md §5.3, re-running Stage 3 with Llama 3.3 8B) — `generation_model` is already a single `config.py` setting, so this is a config change + rerun later, not new code.
- Real-tokenizer-based chunking, sentence-boundary-aware chunking.
- Retry/backoff, caching, or any resilience layer beyond a clear error message.

## Operating constraints (carried over from CLAUDE.md)

No `git commit` and no PR creation are to be performed by Claude Code in this repository; this applies to this design doc and all subsequent implementation work.
