"""The Colab notebooks (notebooks/*.ipynb) are up to date with the tutorials and run clean.

Why: the notebooks are generated from docs/tutorials/*.md by
notebooks/build_notebooks.py, so the tutorial pages stay the single source of
truth. These tests check (1) that nobody edited a tutorial without rebuilding
its notebook, (2) that each notebook has its install cell and Colab badge, and
(3) that every notebook executes top to bottom in a real Jupyter kernel with
no error, which includes all of the tutorials' asserts on range and velocity
against the simulated truth and the notebook-only plot cells.

Execution uses the locally installed package (the install cell only installs
when the package is missing, as on a fresh Colab machine), on the CPU, in a
temporary folder. It is skipped when nbformat / nbclient / ipykernel are not
installed: ``pip install -e ".[notebooks]"``.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TUTORIALS = sorted((ROOT / "docs" / "tutorials").glob("[0-9][0-9]_*.md"))
NOTEBOOKS = ROOT / "notebooks"

nbformat = pytest.importorskip("nbformat")
sys.path.insert(0, str(NOTEBOOKS))
import build_notebooks  # noqa: E402

HAVE_KERNEL = all(importlib.util.find_spec(m) for m in ("nbclient", "ipykernel"))


def test_one_notebook_per_tutorial():
    have = sorted(p.stem for p in NOTEBOOKS.glob("*.ipynb"))
    assert have == [p.stem for p in TUTORIALS], "run: python notebooks/build_notebooks.py"


@pytest.mark.parametrize("md", TUTORIALS, ids=lambda p: p.stem)
def test_notebook_is_up_to_date_with_its_tutorial(md):
    nb_path = NOTEBOOKS / f"{md.stem}.ipynb"
    assert nb_path.exists(), f"missing {nb_path.name}: run python notebooks/build_notebooks.py"
    assert nb_path.read_text(encoding="utf-8") == build_notebooks.render(build_notebooks.build(md)), \
        f"{nb_path.name} is out of date with {md.name}: run python notebooks/build_notebooks.py"


@pytest.mark.parametrize("md", TUTORIALS, ids=lambda p: p.stem)
def test_notebook_structure_badge_and_no_stored_outputs(md):
    nb = nbformat.read(NOTEBOOKS / f"{md.stem}.ipynb", as_version=4)
    install = nb.cells[1]
    assert install.cell_type == "code" and "pip" in install.source and "radarbench[plot] @ git+" in install.source
    code = [c for c in nb.cells if c.cell_type == "code"]
    assert all(not c.get("outputs") for c in code), "commit notebooks without outputs"
    assert any("assert" in c.source and ("velocity" in c.source or "rate" in c.source) for c in code), \
        "the notebook must check velocity against truth, like its tutorial"
    assert build_notebooks.badge(md.stem) in md.read_text(encoding="utf-8"), f"{md.name} lacks its Colab badge"
    assert build_notebooks.badge(md.stem) in (ROOT / "docs" / "all_tutorials.md").read_text(encoding="utf-8"), \
        f"docs/all_tutorials.md lacks the Colab badge for {md.stem}"


@pytest.mark.skipif(not HAVE_KERNEL, reason="needs nbclient and ipykernel: pip install -e '.[notebooks]'")
@pytest.mark.parametrize("md", TUTORIALS, ids=lambda p: p.stem)
def test_notebook_runs_clean(md, tmp_path):
    from nbclient import NotebookClient

    nb = nbformat.read(NOTEBOOKS / f"{md.stem}.ipynb", as_version=4)
    client = NotebookClient(nb, timeout=600, kernel_name="python3",
                            resources={"metadata": {"path": str(tmp_path)}})
    client.execute()  # raises CellExecutionError, with the failing cell and traceback, on any error
    errors = [o for c in nb.cells if c.cell_type == "code" for o in c.get("outputs", [])
              if o.get("output_type") == "error"]
    assert not errors
    images = sum("image/png" in o.get("data", {}) for c in nb.cells if c.cell_type == "code"
                 for o in c.get("outputs", []))
    assert images >= 1, "the notebook's plot cells drew nothing"
