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
    first_rewritten_query: str | None = None
    llm_call_count: int = 0
    retrieval_latency_ms: float = 0.0
    generation_latency_ms: float = 0.0
    rewrite_latency_ms: float = 0.0
    retry_attempted: bool = False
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
