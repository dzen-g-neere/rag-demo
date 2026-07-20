# RAG Implementation Plan: From Naive Retrieval to Agentic RAG
**Author:** Dmitrii Zalevskii — Master's in Global Software Development, Hochschule Fulda
**Course:** Advanced Machine Learning — Presentation Proposal
**Domain corpus:** History of Programming Languages

---

## 1. Project Overview

This plan operationalizes the presentation *"From Naive Retrieval to Agentic RAG: A Progressive Live-Coded Demo"* into a concrete, reproducible implementation. The goal is to build, run, and **scientifically compare three RAG strategies** — naive retrieval, cross-encoder re-ranking, and agentic query rewriting — on a single domain corpus, using consistent metrics so the differences are measurable, not just anecdotal.

Hardware target: Lenovo Legion 5 (RTX 5060, 8GB VRAM, 32GB DDR5 RAM, 2TB SSD) — fully local, no cloud API dependency during the live demo.

---

## 2. Corpus: History of Programming Languages

### 2.1 Source Selection

| Source | Content | Format | Notes |
|---|---|---|---|
| Wikipedia articles | "History of programming languages", "Timeline of programming languages", individual language pages (Fortran, COBOL, Lisp, C, Smalltalk, Python, Java, JavaScript, Rust, Go) | HTML → plain text | Use the `wikipedia` Python package or `wikipedia-api` to pull clean article text; CC-BY-SA licensed, safe for academic use |
| Wikibooks / online CS history pages | Supplementary detail on paradigm shifts (procedural, OOP, functional) | HTML → text | Optional, adds paradigm-diversity to the corpus |
| Manually written summaries | 2-3 short paragraphs on niche/obscure languages (e.g. ALGOL, Prolog, Erlang) | Markdown | Deliberately included to create **ambiguous/low-coverage queries** for the Stage 1 failure case |

**Target corpus size:** 15-20 documents, 300-1500 words each, yielding roughly 80-150 chunks after splitting — large enough to show retrieval noise, small enough to embed and index in seconds during a live demo.

### 2.2 Acquisition Method

```python
import wikipedia
topics = [
    "History of programming languages",
    "Timeline of programming languages",
    "Fortran", "COBOL", "Lisp (programming language)",
    "C (programming language)", "Smalltalk", "Python (programming language)",
    "Java (programming language)", "JavaScript", "Rust (programming language)",
    "Go (programming language)", "ALGOL", "Prolog", "Erlang (programming language)"
]
docs = {t: wikipedia.page(t).content for t in topics}
```

Save each article as a `.md` file under `corpus/` for version control and easy inspection during the demo.

### 2.3 Deliberate Ambiguity for the Failure Case

Include at least one query type where lexical overlap is misleading, e.g.:
> "Which language introduced garbage collection first?"

This query has multiple defensible answers across the corpus (Lisp vs. Java popularization vs. others), making it ideal to expose Stage 1's weakness and Stage 3's correction.

---

## 3. Model Stack

| Component | Model | Size / Quantization | VRAM Footprint | Role |
|---|---|---|---|---|
| Embedding model | `nomic-embed-text` (via Ollama or sentence-transformers) | ~137M params | <500MB | Chunk + query embedding for Stage 1 & 2 |
| Cross-encoder re-ranker | `ms-marco-MiniLM-L-6-v2` | ~22M params | Negligible (CPU-fine) | Rescoring top-k in Stage 2 |
| Primary LLM (generation + agentic rewriting) | **Qwen3.5-9B (Q4_K_M)** | 9B, 4-bit | ~6.6-7GB | Query rewriting (Stage 3), final answer generation (all stages) |
| Fallback / comparison LLM | **Llama 3.3 8B (Q4)** | 8B, 4-bit | ~6GB | Optional second LLM run to check whether findings generalize across models |
| Serving runtime | Ollama | — | — | Local inference server for both LLMs, offline-safe |
| Vector store | ChromaDB (or FAISS) | — | — | Top-k cosine similarity search, persisted locally |

Both LLMs fit comfortably within the RTX 5060's 8GB VRAM ceiling at Q4 quantization, leaving headroom for the embedding model and re-ranker to run concurrently.

---

## 4. Pipeline Architecture per Stage

### Stage 1 — Naive Retrieval
1. Chunk corpus into ~300-500 token segments.
2. Embed chunks with `nomic-embed-text`; store in ChromaDB.
3. Embed incoming query; retrieve top-k (k=5) via cosine similarity.
4. Pass retrieved chunks + query to Qwen3.5-9B for generation.
5. Log: query → retrieved chunk IDs → similarity scores → final answer.

### Stage 2 — Cross-Encoder Re-Ranking
1. Same retrieval as Stage 1, but over-fetch top-20 candidates.
2. Rescore all 20 with `ms-marco-MiniLM-L-6-v2` cross-encoder.
3. Select new top-5 by re-rank score; pass to LLM for generation.
4. Log: original ranking vs. re-ranked ordering, score deltas.

### Stage 3 — Agentic Query Rewriting
1. Pass ambiguous query to Qwen3.5-9B with an intent-clarification prompt.
2. LLM outputs a rewritten/decomposed query (or sub-queries for multi-hop cases).
3. Re-run Stage 2 pipeline (retrieval + re-rank) on the rewritten query.
4. Generate final answer; log original query, rewritten query, and answer.

---

## 5. Scientific Comparison Methodology

To make the three-stage comparison rigorous rather than anecdotal, evaluate all stages against the **same fixed query set** (10-15 queries, including 3-4 deliberately ambiguous ones) using the following metrics.

| Metric | Definition | Purpose |
|---|---|---|
| Recall@k | Fraction of queries where the ground-truth chunk appears in top-k | Measures raw retrieval quality |
| Mean Reciprocal Rank (MRR) | Average of 1/rank of the first relevant chunk | Measures ranking quality, not just presence |
| Latency (ms) | End-to-end time per query, split into retrieval time vs. LLM time | Quantifies the cost side of the trade-off |
| LLM call count | Number of LLM invocations per query | Direct cost proxy (relevant for Stage 3's extra rewriting call) |
| Faithfulness score | Manual or LLM-judged check: does the generated answer strictly use retrieved context, no hallucination | Answers the "faithfulness" discussion question from the proposal |
| Accuracy on ambiguous subset | % of the 3-4 ambiguous queries answered correctly | Directly demonstrates Stage 3's advantage |

### 5.1 Ground Truth Construction
Manually label the "correct" source chunk(s) for each of the 10-15 test queries before running any pipeline — this avoids post-hoc bias when judging which stage "won."

### 5.2 Statistical Presentation
Aggregate results into a single comparison table (Recall@5, MRR, avg latency, avg LLM calls, faithfulness %) across the three stages, plus a bar chart showing accuracy on the ambiguous-query subset specifically — this is the visual that should land the presentation's core argument.

### 5.3 Cross-Model Robustness Check (Optional, Time-Permitting)
Re-run Stage 3 with Llama 3.3 8B instead of Qwen3.5-9B on the same ambiguous queries to check whether the agentic-rewriting improvement is model-agnostic or specific to one LLM — strengthens the "scientific" framing if time allows.

---

## 6. Implementation Timeline

| Phase | Task | Est. Time |
|---|---|---|
| 1 | Corpus acquisition & cleaning (Wikipedia pull, manual ambiguous docs) | 1-2 hrs |
| 2 | Chunking + embedding pipeline + ChromaDB indexing | 1-2 hrs |
| 3 | Stage 1 naive retrieval + generation, sanity check | 1 hr |
| 4 | Stage 2 cross-encoder re-ranking integration | 1-2 hrs |
| 5 | Stage 3 agentic rewriting prompt design + integration | 2 hrs |
| 6 | Ground-truth labeling for 10-15 test queries | 1 hr |
| 7 | Metrics harness (Recall@k, MRR, latency, faithfulness logging) | 2 hrs |
| 8 | Run full comparison, generate charts/tables | 1-2 hrs |
| 9 | Slide assembly + live-demo rehearsal (offline, no WiFi dependency) | 1-2 hrs |

**Total estimated effort:** ~12-16 hours, spread over multiple sessions.

---

## 7. Deliverables for Presentation

- Working local pipeline (Ollama + Qwen3.5-9B/Llama 3.3 8B + ChromaDB + cross-encoder), runnable fully offline.
- Comparison table: Recall@5, MRR, latency, LLM calls, faithfulness across all three stages.
- One clear before/after example on the deliberately ambiguous query, showing Stage 1 failure → Stage 3 correction.
- Optional bar chart: accuracy on ambiguous-query subset, Stage 1 vs. 2 vs. 3.
- Live-coded walkthrough with logging output visible at each stage (query → chunks → scores → rewritten query → answer).

---

## 8. Link to Personal Project

Stage 3's intent-reasoning-before-acting pattern previews the pre-model input control and post-model output validation layers planned for the personal local-LLM security engine project (supervising autonomous agent tool/command calls before execution).