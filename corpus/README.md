# corpus/

Source documents for the RAG pipeline (proposal.md §2). Populated by
`ragdemo.corpus.fetch_wikipedia_corpus` once that's implemented.

- Top-level `.md` files: Wikipedia articles (history + individual languages).
- `ambiguous/`: hand-written summaries of niche languages, deliberately
  included to create low-coverage queries for the Stage 1 failure case (§2.3).
