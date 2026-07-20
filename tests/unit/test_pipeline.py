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
    def rewrite(self, query: str) -> str:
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
