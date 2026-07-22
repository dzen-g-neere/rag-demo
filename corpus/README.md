# corpus/

Source documents for the RAG pipeline (proposal.md §2). 24 articles are
already fetched and committed here — see the root `README.md` for the list
and setup instructions. Fetch more with `ragdemo fetch "<topic>"`, then
rebuild the index with `ragdemo index`.

- Top-level `.md` files: Wikipedia articles, each with a CC BY-SA 4.0
  attribution footer appended automatically (source URL + license notice) —
  don't strip these.
- `ambiguous/`: reserved for hand-written summaries of niche languages, to
  create low-coverage queries for the Stage 1 failure case (§2.3) — not yet
  populated; the current ambiguous/false-premise queries in
  `eval/queries.yaml` instead draw on the regular fetched articles.
