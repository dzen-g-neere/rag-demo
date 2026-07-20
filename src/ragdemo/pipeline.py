"""Composes the shared stage modules into the three pipelines the
proposal compares (proposal.md §4): naive retrieval, cross-encoder
reranking, and agentic query rewriting."""

from dataclasses import dataclass

from ragdemo.generation import Generator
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
    """Rewrite the (possibly ambiguous) query, then run the stage 2 pipeline on it."""
    rewritten = rewriter.rewrite(query)
    result = run_stage2(rewritten, retriever, reranker, generator, k, candidate_k)
    result.log.query = query
    result.log.rewritten_query = rewritten
    result.log.llm_call_count += 1
    return result
