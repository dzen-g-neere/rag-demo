"""Command-line entry point: `ragdemo eval` runs the batch comparison
harness (proposal.md §5) across all three stages."""

import click


@click.group()
def main() -> None:
    """ragdemo: naive retrieval vs. reranking vs. agentic RAG, compared."""


@main.command()
def eval() -> None:
    """Run all three stages over eval/queries.yaml and write results/.

    Not yet implemented — requires the retrieval/reranking/rewriting/
    generation modules to have real (non-stub) implementations first.
    """
    raise click.ClickException("eval: pipeline logic not yet implemented")


if __name__ == "__main__":
    main()
