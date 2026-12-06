"""Smoke tests: every walkthrough notebook executes top to bottom without error.

04_comparison only reads the committed results/ CSVs, so it runs in the fast
tier (and therefore in CI). 01-03 call the real Ollama models and need a
built index, so they are marked integration like the other real-model tests.
"""

from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

NOTEBOOK_DIR = Path(__file__).resolve().parents[2] / "notebooks"


def _execute(notebook_name: str, timeout_s: int) -> None:
    path = NOTEBOOK_DIR / notebook_name
    nb = nbformat.read(path, as_version=4)
    # Executes in memory only — the committed notebook (and its outputs) is untouched.
    NotebookClient(
        nb, timeout=timeout_s, kernel_name="python3", resources={"metadata": {"path": NOTEBOOK_DIR}}
    ).execute()


def test_comparison_notebook_runs_without_models():
    _execute("04_comparison.ipynb", timeout_s=120)


@pytest.mark.integration
@pytest.mark.parametrize(
    "notebook_name",
    ["01_stage1_naive.ipynb", "02_stage2_rerank.ipynb", "03_stage3_agentic.ipynb"],
)
def test_stage_notebook_runs_against_real_models(notebook_name):
    _execute(notebook_name, timeout_s=900)
