"""The HTML and Markdown reports: new sections appear, older reports still render, and user text stays escaped."""

from __future__ import annotations

import copy
import re

import pytest

from bioage.data.synthetic import simulate_clinical
from bioage.evaluation.protocol import ValidationConfig, run_validation
from bioage.reporting import render_html, render_markdown

SECTIONS = ("Does choosing the best model flatter its error?", "Subgroups", "Does the age gap predict death?")


@pytest.fixture(scope="module")
def report():
    res = run_validation(simulate_clinical(n=600, seed=11), ValidationConfig(models=["ridge", "elasticnet"], n_repeats=1,
                                                                            n_bootstrap=50, outcome="mortality"))
    return res.report


def test_follow_up_subgroups_and_nested_selection_are_reported(report):
    html = render_html(report)
    for heading in SECTIONS:
        assert heading in html
    assert "Simulated follow-up" in html and "Hazard ratio" in html
    assert not re.search(r"-0\.0+(?!\d)", html)          # no "-0.00": a rounded zero has no sign
    md = render_markdown(report)
    assert "Follow-up: does the age gap predict death?" in md and "Nested selection" in md and "| Male |" in md


def test_reports_written_by_earlier_versions_still_render(report):
    old = copy.deepcopy(report)
    old["schema"] = "bioage-validation/1"
    for key in ("nested_selection", "subgroups", "outcomes"):
        del old[key]
    for c in old["comparisons"]:
        c["corrected_t_test"].pop("p_value_holm", None)
        c["paired_oof"].pop("wilcoxon_p_holm", None)
    html = render_html(old)
    assert all(h not in html for h in SECTIONS) and "Is the best model really better" in html and "(Holm)" not in html
    assert "Follow-up" not in render_markdown(old)


def test_names_from_the_data_are_escaped(report):
    evil = copy.deepcopy(report)
    evil["subgroups"]["columns"][0]["levels"][0]["level"] = "<script>alert(1)</script>|x"
    evil["outcomes"]["results"][0]["label"] = "<img src=x onerror=alert(1)>"
    html = render_html(evil)
    assert "<script>alert" not in html and "<img src=x" not in html and "&lt;script&gt;" in html
    assert "\\|x" in render_markdown(evil)


def test_too_few_deaths_are_explained_instead_of_charted(report):
    few = copy.deepcopy(report)
    for row in few["outcomes"]["results"]:
        row.update(status="too_few_events", detail="4 deaths; at least 10 are needed.")
        row.pop("hr_per_sd", None)
    html = render_html(few)
    assert "4 deaths; at least 10 are needed." in html and "Hazard ratio of death for an age gap" not in html
