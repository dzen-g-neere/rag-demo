"""Central configuration for the ragdemo pipeline: model names, retrieval
parameters, and filesystem paths, shared by the CLI and the notebooks."""

from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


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
    """

    embedding_model: str = "nomic-embed-text"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    generation_model: str = "qwen3.5:9b-q4_K_M"
    chunk_size_tokens: int = 400
    chunk_overlap_tokens: int = 50
    retrieval_k: int = 5
    rerank_candidate_k: int = 20
    corpus_dir: Path = field(default_factory=lambda: REPO_ROOT / "corpus")
    chroma_dir: Path = field(default_factory=lambda: REPO_ROOT / "data" / "chroma")
    results_dir: Path = field(default_factory=lambda: REPO_ROOT / "results")


settings = Settings()
