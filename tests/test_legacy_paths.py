"""The 1.0 acquisition and integration layers must write where BIOAGE_DATA_DIR says. Before 2.1 their defaults were relative
paths (wherever the command was started) or paths computed from the package directory (site-packages after an install)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from bioage import paths

ROOT = Path(__file__).resolve().parents[1]
HARD_CODED = re.compile(r"""Path\(\s*f?["']data[/"']|/\s*["']data["']\s*/""")


def test_no_module_hard_codes_a_data_directory():
    offenders = []
    for f in sorted(ROOT.glob("bioage/**/*.py")):
        if f.name == "paths.py":
            continue
        for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if HARD_CODED.search(line) and not line.lstrip().startswith("#"):
                offenders.append(f"{f.relative_to(ROOT)}:{n}: {line.strip()}")
    assert not offenders, "\n".join(offenders)


@pytest.fixture
def elsewhere(tmp_path, monkeypatch):
    """BIOAGE_DATA_DIR in one place, the working directory in another, so a stray relative path would show."""
    data, cwd = tmp_path / "data_root", tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.setenv("BIOAGE_DATA_DIR", str(data))
    monkeypatch.chdir(cwd)
    return data, cwd


def test_repository_search_layer_follows_the_data_directory(elsewhere):
    from bioage.acquisition.cache import AcquisitionCache
    from bioage.acquisition.downloader import DownloadManager
    data, cwd = elsewhere
    assert AcquisitionCache().cache_dir == data / "cache" / "acquisition"
    assert DownloadManager().target_root == data / "raw"
    assert paths.processed_dir() == data / "processed" and paths.cache_dir() == data / "cache"
    assert not (cwd / "data").exists()


def test_online_lookup_layer_follows_the_data_directory(elsewhere):
    pytest.importorskip("httpx")  # the integrations package imports its HTTP clients on import
    from bioage.integrations.cache import PersistentBiologicalCache
    from bioage.integrations.provenance import BiologicalProvenanceTracker
    from bioage.integrations.string_client import STRINGClient
    data, cwd = elsewhere
    assert PersistentBiologicalCache().cache_dir == data / "cache" / "integrations"
    assert BiologicalProvenanceTracker().storage_dir == data / "cache" / "provenance"
    assert STRINGClient().edge_file_path == data / "example" / "aging_network_edges.csv"
    assert not (cwd / "data").exists()
