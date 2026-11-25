"""The quickstart notebook is the first thing a reader tries, so it has to keep running.

The version-1.0 notebook went stale because nothing ever ran it. This executes every code cell in order, in one namespace, and
checks the few facts the notebook's text relies on. It does not compare printed numbers with the stored output: those can move in
the last digits between library versions.
"""
import contextlib
import io
import json
from pathlib import Path

import pytest

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "01_quickstart_bioage_x.ipynb"


@pytest.mark.skipif(not NOTEBOOK.is_file(), reason="the notebooks folder is not part of an installed copy")
def test_quickstart_notebook_runs_and_says_what_it_claims(monkeypatch):
    monkeypatch.chdir(NOTEBOOK.parent)
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    namespace = {"__name__": "__main__"}
    printed = io.StringIO()
    for number, cell in enumerate((c for c in nb["cells"] if c["cell_type"] == "code"), start=1):
        with contextlib.redirect_stdout(printed):
            exec(compile("".join(cell["source"]), f"<notebook code cell {number}>", "exec"), namespace)

    # The cohort is simulated and says so.
    assert namespace["ds"].provenance.kind == "synthetic"
    assert "SIMULATED DATA" in printed.getvalue()
    # The protocol beat the baseline on planted truth, and the shuffled-age control fell back to it.
    baseline = namespace["result"].report["models"]["mean"]["metrics"]["mae"]["mean"]
    best = namespace["result"].report["models"][namespace["result"].best_model]["metrics"]
    assert best["mae"]["mean"] < 0.5 * baseline and best["skill"]["mean"] > 0.5
    assert abs(namespace["perm"]["null_skill_mean"]) < 0.1
    # Residual acceleration is uncorrelated with age; raw acceleration is not (the text of section 5 says so).
    oof, name = namespace["oof"], namespace["best"]
    assert abs(oof[f"{name}__resid_accel"].corr(oof["chronological_age"])) < 0.05
    assert abs(namespace["raw"].corr(oof["chronological_age"])) > 0.1
    # Every code cell has a stored output or prints nothing on purpose: none is left unexecuted.
    assert all(c.get("execution_count") for c in nb["cells"] if c["cell_type"] == "code")
