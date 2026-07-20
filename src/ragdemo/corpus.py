"""Corpus acquisition and cleaning (proposal.md §2.2): pulls Wikipedia
articles into corpus/ as versioned Markdown files."""

from pathlib import Path


def fetch_wikipedia_corpus(topics: list[str], output_dir: Path) -> list[Path]:
    """Fetch each topic's Wikipedia article and save it as Markdown.

    Not yet implemented — acquisition logic is a follow-up plan; this
    module only fixes the interface future work fills in.
    """
    raise NotImplementedError(
        "fetch_wikipedia_corpus: acquisition logic not yet implemented"
    )
