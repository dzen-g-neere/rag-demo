"""Command-line entry point: `ragdemo eval` runs the batch comparison
harness (proposal.md §5) across all three stages."""

import time

import matplotlib

matplotlib.use("Agg")

import click
import matplotlib.pyplot as plt
import pandas as pd
import yaml

from ragdemo.chunking import chunk_document
from ragdemo.config import settings
from ragdemo.corpus import fetch_wikipedia_corpus
from ragdemo.generation import OllamaGenerator
from ragdemo.index import build_index
from ragdemo.metrics import mean_reciprocal_rank, recall_at_k
from ragdemo.ollama_client import OllamaUnavailableError
from ragdemo.pipeline import run_stage1, run_stage2, run_stage3
from ragdemo.reranking import CrossEncoderReranker
from ragdemo.retrieval import ChromaRetriever
from ragdemo.rewriting import LLMQueryRewriter


@click.group()
def main() -> None:
    """ragdemo: naive retrieval vs. reranking vs. agentic RAG, compared."""


def _corpus_chunks() -> tuple[list[tuple[str, str]], int]:
    """Chunk every corpus/*.md file (excluding README.md) into (id, text) pairs.

    Shared by `index` and `chunks` so both see identical chunk boundaries.
    Returns the pairs and the number of source documents chunked.
    """
    md_files = sorted(p for p in settings.corpus_dir.rglob("*.md") if p.name != "README.md")
    if not md_files:
        raise click.ClickException(f"No corpus documents found under {settings.corpus_dir}.")

    pairs: list[tuple[str, str]] = []
    for path in md_files:
        text = path.read_text(encoding="utf-8")
        for i, chunk in enumerate(
            chunk_document(text, settings.chunk_size_tokens, settings.chunk_overlap_tokens)
        ):
            pairs.append((f"{path.stem}-{i}", chunk))
    return pairs, len(md_files)


@main.command()
def index() -> None:
    """Rebuild the ChromaDB index from corpus/ (proposal.md §2)."""
    pairs, doc_count = _corpus_chunks()
    chunk_ids = [chunk_id for chunk_id, _ in pairs]
    chunk_texts = [text for _, text in pairs]

    try:
        build_index(chunk_ids, chunk_texts, settings.chroma_dir)
    except OllamaUnavailableError as exc:
        raise click.ClickException(str(exc)) from exc

    click.echo(f"Indexed {len(chunk_texts)} chunks from {doc_count} documents.")


@main.command()
def chunks() -> None:
    """Print every corpus chunk's ID and text, for ground-truth labeling."""
    pairs, _ = _corpus_chunks()
    for chunk_id, text in pairs:
        click.echo(f"=== {chunk_id} ===")
        click.echo(text)
        click.echo("")


@main.command()
@click.argument("topics", nargs=-1, required=True)
def fetch(topics: tuple[str, ...]) -> None:
    """Fetch one or more Wikipedia articles into corpus/ (proposal.md §2.2)."""
    written = fetch_wikipedia_corpus(list(topics), settings.corpus_dir)
    for path in written:
        click.echo(f"Wrote {path}")

    skipped = len(topics) - len(written)
    if skipped:
        click.echo(f"{skipped} topic(s) skipped — see warnings above for why.")
    click.echo(f"Fetched {len(written)} of {len(topics)} requested article(s) into {settings.corpus_dir}.")


@main.command()
def eval() -> None:
    """Run all three stages over eval/queries.yaml and write results/."""
    if not settings.queries_path.exists():
        raise click.ClickException(f"No query file found at {settings.queries_path}.")

    queries = yaml.safe_load(settings.queries_path.read_text(encoding="utf-8"))["queries"]
    total_queries = len(queries)

    retriever = ChromaRetriever()
    reranker = CrossEncoderReranker()
    rewriter = LLMQueryRewriter()
    generator = OllamaGenerator()

    click.echo(f"Running {total_queries} quer{'y' if total_queries == 1 else 'ies'} × 3 stages...")

    rows: list[dict] = []
    eval_start = time.perf_counter()
    try:
        for query_num, entry in enumerate(queries, start=1):
            query_text = entry["text"]
            relevant_ids = set(entry.get("ground_truth_chunk_ids", []))
            ambiguous = bool(entry.get("ambiguous", False))

            click.echo(f"[{query_num}/{total_queries}] {entry['id']}: {query_text}")

            for stage_label, run_stage in (
                (
                    "stage1_naive",
                    lambda: run_stage1(query_text, retriever, generator, settings.retrieval_k),
                ),
                (
                    "stage2_rerank",
                    lambda: run_stage2(
                        query_text,
                        retriever,
                        reranker,
                        generator,
                        settings.retrieval_k,
                        settings.rerank_candidate_k,
                    ),
                ),
                (
                    "stage3_agentic",
                    lambda: run_stage3(
                        query_text,
                        rewriter,
                        retriever,
                        reranker,
                        generator,
                        settings.retrieval_k,
                        settings.rerank_candidate_k,
                    ),
                ),
            ):
                click.echo(f"  {stage_label}...", nl=False)
                stage_start = time.perf_counter()
                result = run_stage()
                click.echo(f" done ({time.perf_counter() - stage_start:.1f}s)")

                log = result.log
                rows.append(
                    {
                        "query_id": entry["id"],
                        "query": log.query,
                        "stage": log.stage,
                        "ambiguous": ambiguous,
                        "retrieved_ids": ";".join(log.retrieved_ids),
                        "first_rewritten_query": log.first_rewritten_query or "",
                        "rewritten_query": log.rewritten_query or "",
                        "llm_call_count": log.llm_call_count,
                        "retrieval_latency_ms": log.retrieval_latency_ms,
                        "generation_latency_ms": log.generation_latency_ms,
                        "rewrite_latency_ms": log.rewrite_latency_ms,
                        "retry_attempted": log.retry_attempted,
                        "answer": log.answer,
                        "recall_at_k": recall_at_k(log.retrieved_ids, relevant_ids),
                        "mrr": mean_reciprocal_rank(log.retrieved_ids, relevant_ids),
                        # Left blank for manual grading (proposal.md §5) — Y/N, not a
                        # decimal score: faithfulness = "did the answer only use
                        # retrieved context, no unsupported claims?"; accuracy =
                        # "did the answer correctly resolve the query?". Binary
                        # keeps each judgment defensible without a reference judge.
                        "faithfulness": "",
                        "accuracy": "",
                    }
                )
    except OllamaUnavailableError as exc:
        raise click.ClickException(str(exc)) from exc
    except RuntimeError as exc:
        raise click.ClickException(str(exc)) from exc

    click.echo(f"All queries done in {time.perf_counter() - eval_start:.1f}s total.")

    settings.results_dir.mkdir(parents=True, exist_ok=True)
    per_query = pd.DataFrame(rows)
    per_query.to_csv(settings.results_dir / "per_query_log.csv", index=False)

    comparison = (
        per_query.groupby("stage")[
            [
                "recall_at_k",
                "mrr",
                "retrieval_latency_ms",
                "generation_latency_ms",
                "rewrite_latency_ms",
                "llm_call_count",
                "retry_attempted",
            ]
        ]
        .mean()
        .reset_index()
    )
    comparison.to_csv(settings.results_dir / "comparison.csv", index=False)

    ambiguous_rows = per_query[per_query["ambiguous"]]
    chart_path = settings.results_dir / "ambiguous_accuracy.png"
    if ambiguous_rows.empty:
        click.echo(f"No ambiguous queries in the query set — skipping {chart_path}.")
    else:
        ambiguous_recall = ambiguous_rows.groupby("stage")["recall_at_k"].mean()
        fig, ax = plt.subplots()
        ambiguous_recall.plot.bar(ax=ax)
        ax.set_ylabel("Recall@k (retrieval hit rate — not judged answer accuracy)")
        ax.set_title("Retrieval recall on ambiguous queries, by stage")
        fig.tight_layout()
        fig.savefig(chart_path)
        plt.close(fig)

    click.echo(
        f"Wrote {settings.results_dir / 'per_query_log.csv'} and "
        f"{settings.results_dir / 'comparison.csv'}."
    )


@main.command()
@click.argument("query_text")
@click.option(
    "--stage",
    "stages",
    multiple=True,
    type=click.Choice(["stage1", "stage2", "stage3"]),
    help="Restrict to specific stage(s) (repeatable). Default: run all three.",
)
@click.option(
    "--stats", is_flag=True, help="Also print retrieved chunk ids, latencies, and LLM call count."
)
def query(query_text: str, stages: tuple[str, ...], stats: bool) -> None:
    """Run an ad-hoc query against one or more stages, without needing eval/queries.yaml."""
    selected_stages = list(stages) if stages else ["stage1", "stage2", "stage3"]

    retriever = ChromaRetriever()
    reranker = CrossEncoderReranker()
    rewriter = LLMQueryRewriter()
    generator = OllamaGenerator()

    stage_runners = {
        "stage1": lambda: run_stage1(query_text, retriever, generator, settings.retrieval_k),
        "stage2": lambda: run_stage2(
            query_text,
            retriever,
            reranker,
            generator,
            settings.retrieval_k,
            settings.rerank_candidate_k,
        ),
        "stage3": lambda: run_stage3(
            query_text,
            rewriter,
            retriever,
            reranker,
            generator,
            settings.retrieval_k,
            settings.rerank_candidate_k,
        ),
    }

    try:
        for stage_name in selected_stages:
            result = stage_runners[stage_name]()
            log = result.log
            click.echo(f"--- {log.stage} ---")
            click.echo(f"Answer: {log.answer}")
            if stats:
                click.echo(f"  Retrieved chunks: {', '.join(log.retrieved_ids)}")
                if log.rewritten_query:
                    if log.retry_attempted:
                        click.echo(f"  First rewrite attempt: {log.first_rewritten_query}")
                        click.echo(f"  Rewritten query (after retry): {log.rewritten_query}")
                    else:
                        click.echo(f"  Rewritten query: {log.rewritten_query}")
                    click.echo(f"  Rewrite latency: {log.rewrite_latency_ms:.1f}ms")
                    click.echo(f"  Retried after insufficient context: {log.retry_attempted}")
                click.echo(f"  Retrieval latency: {log.retrieval_latency_ms:.1f}ms")
                click.echo(f"  Generation latency: {log.generation_latency_ms:.1f}ms")
                click.echo(f"  LLM calls: {log.llm_call_count}")
    except OllamaUnavailableError as exc:
        raise click.ClickException(str(exc)) from exc
    except RuntimeError as exc:
        raise click.ClickException(str(exc)) from exc


if __name__ == "__main__":
    main()
