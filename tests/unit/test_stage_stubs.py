import pytest

from ragdemo.generation import OllamaGenerator
from ragdemo.reranking import CrossEncoderReranker
from ragdemo.retrieval import Chunk, ChromaRetriever
from ragdemo.rewriting import LLMQueryRewriter


def test_chroma_retriever_not_yet_implemented():
    with pytest.raises(NotImplementedError):
        ChromaRetriever().retrieve("query", k=5)


def test_cross_encoder_reranker_not_yet_implemented():
    candidate = Chunk(id="c0", text="text", score=0.5)
    with pytest.raises(NotImplementedError):
        CrossEncoderReranker().rerank("query", [candidate], k=1)


def test_llm_query_rewriter_not_yet_implemented():
    with pytest.raises(NotImplementedError):
        LLMQueryRewriter().rewrite("query")


def test_ollama_generator_not_yet_implemented():
    with pytest.raises(NotImplementedError):
        OllamaGenerator().generate("query", [])
