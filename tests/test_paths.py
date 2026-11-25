"""Where data and runs go by default. An installed copy must never write into site-packages."""

from __future__ import annotations

from bioage import paths


def test_environment_variables_win(monkeypatch, tmp_path):
    monkeypatch.setenv("BIOAGE_DATA_DIR", str(tmp_path / "d"))
    monkeypatch.setenv("BIOAGE_RUNS_DIR", str(tmp_path / "r"))
    assert paths.data_dir() == tmp_path / "d" and paths.runs_dir() == tmp_path / "r"
    assert paths.reference_dir() == tmp_path / "d" / "reference"


def test_a_source_checkout_keeps_its_folders_next_to_the_code(monkeypatch, tmp_path):
    monkeypatch.delenv("BIOAGE_DATA_DIR", raising=False)
    monkeypatch.delenv("BIOAGE_RUNS_DIR", raising=False)
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    (checkout / "pyproject.toml").write_text("[project]\nname = 'x'\n")
    monkeypatch.setattr(paths, "PROJECT_ROOT", checkout)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert paths.data_dir() == checkout / "data" and paths.runs_dir() == checkout / "runs"


def test_an_installed_copy_uses_the_directory_it_was_started_from(monkeypatch, tmp_path):
    monkeypatch.delenv("BIOAGE_DATA_DIR", raising=False)
    monkeypatch.delenv("BIOAGE_RUNS_DIR", raising=False)
    site_packages_parent = tmp_path / "lib" / "python3" / "site-packages"
    site_packages_parent.mkdir(parents=True)  # no pyproject.toml here, as in a wheel install
    monkeypatch.setattr(paths, "PROJECT_ROOT", site_packages_parent)
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    assert paths.data_dir() == work / "data" and paths.runs_dir() == work / "runs"
    assert not list(site_packages_parent.iterdir())
