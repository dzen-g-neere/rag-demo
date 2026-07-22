"""Composes the shared stage modules into the three pipelines the
proposal compares (proposal.md §4): naive retrieval, cross-encoder
reranking, and agentic query rewriting."""

from dataclasses import dataclass

from ragdemo.generation import INSUFFICIENT_CONTEXT_MARKER, Generator
from ragdemo.metrics import QueryLog, timer
from ragdemo.reranking import Reranker
from ragdemo.retrieval import Retriever
from ragdemo.rewriting import QueryRewriter


@dataclass
class PipelineResult:
    """What every stage returns, so the eval harness can treat them alike."""

    log: QueryLog
    answer: str


def run_stage1(query: str, retriever: Retriever, generator: Generator, k: int) -> PipelineResult:
    """Naive retrieval: embed + top-k similarity search, straight to generation."""
    with timer() as retrieval_ms:
        chunks = retriever.retrieve(query, k)
    with timer() as generation_ms:
        answer = generator.generate(query, chunks)
    log = QueryLog(
        query=query,
        stage="stage1_naive",
        retrieved_ids=[c.id for c in chunks],
        llm_call_count=1,
        retrieval_latency_ms=retrieval_ms[0],
        generation_latency_ms=generation_ms[0],
        answer=answer,
    )
    return PipelineResult(log=log, answer=answer)


def run_stage2(
    query: str,
    retriever: Retriever,
    reranker: Reranker,
    generator: Generator,
    k: int,
    candidate_k: int,
) -> PipelineResult:
    """Over-fetch candidates, rerank with the cross-encoder, then generate."""
    with timer() as retrieval_ms:
        candidates = retriever.retrieve(query, candidate_k)
        chunks = reranker.rerank(query, candidates, k)
    with timer() as generation_ms:
        answer = generator.generate(query, chunks)
    log = QueryLog(
        query=query,
        stage="stage2_rerank",
        retrieved_ids=[c.id for c in chunks],
        llm_call_count=1,
        retrieval_latency_ms=retrieval_ms[0],
        generation_latency_ms=generation_ms[0],
        answer=answer,
    )
    return PipelineResult(log=log, answer=answer)


def run_stage3(
    query: str,
    rewriter: QueryRewriter,
    retriever: Retriever,
    reranker: Reranker,
    generator: Generator,
    k: int,
    candidate_k: int,
) -> PipelineResult:
    """Rewrite the (possibly ambiguous) query, then run the stage 2 pipeline on it.

    If the resulting answer reports insufficient context (generation.py's
    exact marker), retry once with a fresh rewrite informed by the failed
    attempt, rather than giving up on the first try — agentic self-correction,
    bounded to a single retry so cost/latency stay predictable.
    """
    with timer() as rewrite_ms:
        first_rewritten = rewriter.rewrite(query)
    result = run_stage2(first_rewritten, retriever, reranker, generator, k, candidate_k)
    total_rewrite_ms = rewrite_ms[0]
    rewrite_calls = 1
    retried = False
    final_rewritten = first_rewritten

    if result.answer.startswith(INSUFFICIENT_CONTEXT_MARKER):
        retried = True
        with timer() as retry_rewrite_ms:
            final_rewritten = rewriter.rewrite(query, previous_attempt=first_rewritten)
        retry_result = run_stage2(final_rewritten, retriever, reranker, generator, k, candidate_k)

        total_rewrite_ms += retry_rewrite_ms[0]
        rewrite_calls += 1
        result.log.retrieval_latency_ms += retry_result.log.retrieval_latency_ms
        result.log.generation_latency_ms += retry_result.log.generation_latency_ms
        result.log.llm_call_count += retry_result.log.llm_call_count
        result.log.retrieved_ids = retry_result.log.retrieved_ids
        result.log.answer = retry_result.log.answer
        result.answer = retry_result.answer

    result.log.query = query
    result.log.stage = "stage3_agentic"
    result.log.rewritten_query = final_rewritten
    result.log.first_rewritten_query = first_rewritten
    result.log.rewrite_latency_ms = total_rewrite_ms
    result.log.retry_attempted = retried
    result.log.llm_call_count += rewrite_calls
    return result
