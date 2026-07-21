import time

from ragdemo.pipeline import run_stage1, run_stage2, run_stage3
from ragdemo.retrieval import Chunk

CHUNKS = [Chunk(id=f"c{i}", text=f"text {i}", score=1.0 - i * 0.1) for i in range(5)]


class FakeRetriever:
    def __init__(self, chunks: list[Chunk]):
        self._chunks = chunks

    def retrieve(self, query: str, k: int) -> list[Chunk]:
        return self._chunks[:k]


class FakeReranker:
    def rerank(self, query: str, candidates: list[Chunk], k: int) -> list[Chunk]:
        return list(reversed(candidates))[:k]


class FakeGenerator:
    def __init__(self):
        self.calls: list[tuple[str, list[Chunk]]] = []

    def generate(self, query: str, context: list[Chunk]) -> str:
        self.calls.append((query, context))
        return f"answer for: {query}"


class FakeRewriter:
    def rewrite(self, query: str, previous_attempt: str | None = None) -> str:
        return f"rewritten: {query}"


def test_stage1_retrieves_top_k_and_generates_once():
    generator = FakeGenerator()
    result = run_stage1("query", FakeRetriever(CHUNKS), generator, k=3)
    assert result.log.retrieved_ids == ["c0", "c1", "c2"]
    assert result.log.llm_call_count == 1
    assert len(generator.calls) == 1


def test_stage2_reranks_over_fetched_candidates():
    generator = FakeGenerator()
    result = run_stage2(
        "query", FakeRetriever(CHUNKS), FakeReranker(), generator, k=2, candidate_k=5
    )
    assert result.log.retrieved_ids == ["c4", "c3"]
    assert result.log.stage == "stage2_rerank"


def test_stage3_rewrites_query_before_stage2_and_counts_two_llm_calls():
    generator = FakeGenerator()
    result = run_stage3(
        "ambiguous query",
        FakeRewriter(),
        FakeRetriever(CHUNKS),
        FakeReranker(),
        generator,
        k=2,
        candidate_k=5,
    )
    assert result.log.query == "ambiguous query"
    assert result.log.rewritten_query == "rewritten: ambiguous query"
    assert result.log.llm_call_count == 2
    assert generator.calls[0][0] == "rewritten: ambiguous query"


def test_stage3_log_stage_is_agentic_not_inherited_from_stage2():
    generator = FakeGenerator()
    result = run_stage3(
        "ambiguous query",
        FakeRewriter(),
        FakeRetriever(CHUNKS),
        FakeReranker(),
        generator,
        k=2,
        candidate_k=5,
    )
    assert result.log.stage == "stage3_agentic"


class SlowFakeRewriter:
    def rewrite(self, query: str) -> str:
        time.sleep(0.01)
        return f"rewritten: {query}"


def test_stage3_measures_rewrite_latency_separately():
    generator = FakeGenerator()
    result = run_stage3(
        "ambiguous query",
        SlowFakeRewriter(),
        FakeRetriever(CHUNKS),
        FakeReranker(),
        generator,
        k=2,
        candidate_k=5,
    )
    assert result.log.rewrite_latency_ms > 0


def test_stage1_and_stage2_leave_rewrite_latency_at_zero():
    generator = FakeGenerator()
    stage1_result = run_stage1("query", FakeRetriever(CHUNKS), generator, k=3)
    stage2_result = run_stage2(
        "query", FakeRetriever(CHUNKS), FakeReranker(), generator, k=2, candidate_k=5
    )
    assert stage1_result.log.rewrite_latency_ms == 0.0
    assert stage2_result.log.rewrite_latency_ms == 0.0


class FailThenSucceedGenerator:
    """Reports insufficient context on the first call, answers normally after."""

    def __init__(self):
        self.calls: list[str] = []

    def generate(self, query: str, context: list[Chunk]) -> str:
        self.calls.append(query)
        if len(self.calls) == 1:
            return "INSUFFICIENT CONTEXT: nothing relevant in the retrieved chunks"
        return f"answer for: {query}"


class AlwaysInsufficientGenerator:
    """Reports insufficient context on every call."""

    def generate(self, query: str, context: list[Chunk]) -> str:
        return "INSUFFICIENT CONTEXT: still nothing relevant"


class TrackingRewriter:
    """Records every call so tests can assert on the retry's arguments."""

    def __init__(self):
        self.calls: list[tuple[str, str | None]] = []

    def rewrite(self, query: str, previous_attempt: str | None = None) -> str:
        self.calls.append((query, previous_attempt))
        if previous_attempt is None:
            return f"rewritten: {query}"
        return f"retry-rewritten: {query}"


def test_stage3_retries_once_when_first_answer_reports_insufficient_context():
    generator = FailThenSucceedGenerator()
    rewriter = TrackingRewriter()

    result = run_stage3(
        "ambiguous query", rewriter, FakeRetriever(CHUNKS), FakeReranker(), generator, k=2, candidate_k=5
    )

    assert result.log.retry_attempted is True
    assert rewriter.calls == [
        ("ambiguous query", None),
        ("ambiguous query", "rewritten: ambiguous query"),
    ]
    assert result.log.first_rewritten_query == "rewritten: ambiguous query"
    assert result.log.rewritten_query == "retry-rewritten: ambiguous query"
    assert result.log.llm_call_count == 4
    assert result.answer == "answer for: retry-rewritten: ambiguous query"
    assert result.log.answer == result.answer
    assert not result.answer.startswith("INSUFFICIENT CONTEXT:")


def test_stage3_does_not_retry_when_first_answer_is_satisfactory():
    generator = FakeGenerator()
    rewriter = TrackingRewriter()

    result = run_stage3(
        "query", rewriter, FakeRetriever(CHUNKS), FakeReranker(), generator, k=2, candidate_k=5
    )

    assert result.log.retry_attempted is False
    assert len(rewriter.calls) == 1
    assert result.log.llm_call_count == 2
    assert result.log.first_rewritten_query == result.log.rewritten_query


def test_stage3_stops_after_one_retry_even_if_still_insufficient():
    generator = AlwaysInsufficientGenerator()
    rewriter = TrackingRewriter()

    result = run_stage3(
        "query", rewriter, FakeRetriever(CHUNKS), FakeReranker(), generator, k=2, candidate_k=5
    )

    assert result.log.retry_attempted is True
    assert len(rewriter.calls) == 2
    assert result.log.llm_call_count == 4
    assert result.answer.startswith("INSUFFICIENT CONTEXT:")


class SlowFailThenSucceedGenerator:
    """Like FailThenSucceedGenerator, but each call takes measurable time,
    so the test can verify latency is summed across both attempts."""

    def __init__(self):
        self.calls: list[str] = []

    def generate(self, query: str, context: list[Chunk]) -> str:
        self.calls.append(query)
        time.sleep(0.01)
        if len(self.calls) == 1:
            return "INSUFFICIENT CONTEXT: nothing relevant in the retrieved chunks"
        return f"answer for: {query}"


def test_stage3_retry_sums_generation_latency_across_both_attempts():
    single_attempt_result = run_stage2(
        "query", FakeRetriever(CHUNKS), FakeReranker(), SlowFailThenSucceedGenerator(), k=2, candidate_k=5
    )
    retried_result = run_stage3(
        "query",
        TrackingRewriter(),
        FakeRetriever(CHUNKS),
        FakeReranker(),
        SlowFailThenSucceedGenerator(),
        k=2,
        candidate_k=5,
    )

    # The retried run made two generate() calls (~0.01s each); a single
    # stage2 call only makes one. Summed latency should reflect that.
    assert retried_result.log.generation_latency_ms > single_attempt_result.log.generation_latency_ms
