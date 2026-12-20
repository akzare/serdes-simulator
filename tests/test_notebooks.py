from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

NOTEBOOKS = Path(__file__).resolve().parents[1] / "notebooks"
NOTEBOOK_NAMES = sorted(p.name for p in NOTEBOOKS.glob("*.ipynb"))


def test_every_tutorial_notebook_is_found():
    assert len(NOTEBOOK_NAMES) >= 7, NOTEBOOK_NAMES


@pytest.mark.parametrize("notebook_name", NOTEBOOK_NAMES)
def test_tutorial_notebook_runs_from_a_clean_kernel(notebook_name):
    # Notebooks use the measured IEEE 802.3ck channel when data/ieee_3ck/ exists and a synthetic
    # channel otherwise, so they run (with different numbers) in both cases.
    path = NOTEBOOKS / notebook_name
    notebook = nbformat.read(path, as_version=4)
    client = NotebookClient(
        notebook,
        timeout=900,
        kernel_name="python3",
        resources={"metadata": {"path": str(NOTEBOOKS.parent)}},
    )
    client.execute()
