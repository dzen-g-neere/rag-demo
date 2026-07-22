"""Central configuration for the ragdemo pipeline: model names, retrieval
parameters, and filesystem paths, shared by the CLI and the notebooks."""

import os
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

_DEFAULT_WIKIPEDIA_USER_AGENT = (
    "ragdemo/0.1 (educational RAG demo project, corpus acquisition step; "
    "contact: set RAGDEMO_WIKIPEDIA_USER_AGENT)"
)


@dataclass(frozen=True)
class Settings:
    """Tunable pipeline settings.

    Attributes:
        embedding_model: Ollama model name used to embed chunks and queries.
        reranker_model: sentence-transformers cross-encoder model name.
        generation_model: Ollama model name used for answer generation and
            query rewriting.
        chunk_size_tokens: Target chunk size, in tokens, for corpus splitting.
        chunk_overlap_tokens: Token overlap between adjacent chunks.
        retrieval_k: Chunks returned by naive retrieval (stage 1) and the
            final count passed to generation after reranking.
        rerank_candidate_k: Candidates over-fetched before reranking
            (stage 2 and 3).
        corpus_dir: Directory containing the committed source documents.
        chroma_dir: Directory where the persisted vector store lives.
        results_dir: Directory where eval-harness output is written.
        chroma_collection_name: Name of the ChromaDB collection built by
            `ragdemo.index.build_index` and queried by `ChromaRetriever`.
        queries_path: Path to the fixed query set consumed by `ragdemo eval`.
        wikipedia_user_agent: User-Agent sent with every Wikipedia API request
            (their API policy requires one identifying the client and a
            contact point). Override via the RAGDEMO_WIKIPEDIA_USER_AGENT
            env var without touching code.
    """

    embedding_model: str = "nomic-embed-text"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    generation_model: str = "llama3.1:8b"
    chunk_size_tokens: int = 400
    chunk_overlap_tokens: int = 50
    retrieval_k: int = 5
    rerank_candidate_k: int = 20
    corpus_dir: Path = field(default_factory=lambda: REPO_ROOT / "corpus")
    chroma_dir: Path = field(default_factory=lambda: REPO_ROOT / "data" / "chroma")
    results_dir: Path = field(default_factory=lambda: REPO_ROOT / "results")
    chroma_collection_name: str = "ragdemo_chunks"
    queries_path: Path = field(default_factory=lambda: REPO_ROOT / "eval" / "queries.yaml")
    wikipedia_user_agent: str = field(
        default_factory=lambda: os.environ.get(
            "RAGDEMO_WIKIPEDIA_USER_AGENT", _DEFAULT_WIKIPEDIA_USER_AGENT
        )
    )


settings = Settings()
