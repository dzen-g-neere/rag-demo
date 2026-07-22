"""Corpus acquisition and cleaning (proposal.md §2.2): pulls Wikipedia
articles into corpus/ as versioned Markdown files."""

import re
import warnings
from pathlib import Path

import wikipedia

from ragdemo.config import settings

wikipedia.set_user_agent(settings.wikipedia_user_agent)

_ATTRIBUTION_TEMPLATE = """

---

*Source: [{title}]({url}) — Wikipedia, the free encyclopedia. Licensed under \
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Retrieved via \
the Wikipedia API; content shown unmodified from the source article.*
"""


def _slugify(title: str) -> str:
    """Turn a Wikipedia page title into a filesystem-safe, lowercase slug."""
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


def fetch_wikipedia_corpus(topics: list[str], output_dir: Path) -> list[Path]:
    """Fetch each topic's Wikipedia article and save it as Markdown.

    Topics that fail to resolve (disambiguation, not found) are skipped
    with a warning rather than aborting the whole batch. Each file gets a
    CC BY-SA attribution footer (source URL + license notice), since
    Wikipedia's license requires attribution on reuse.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for topic in topics:
        try:
            page = wikipedia.page(topic, auto_suggest=False)
        except (wikipedia.exceptions.DisambiguationError, wikipedia.exceptions.PageError) as exc:
            warnings.warn(f"Skipping '{topic}': {exc}")
            continue
        path = output_dir / f"{_slugify(page.title)}.md"
        attribution = _ATTRIBUTION_TEMPLATE.format(title=page.title, url=page.url)
        path.write_text(page.content + attribution, encoding="utf-8")
        written.append(path)
    return written
