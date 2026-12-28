"""Filesystem layout.

All locations can be overridden with environment variables so that tests,
containers and shared servers never have to write into the source tree:

    BIOAGE_DATA_DIR   root for datasets, raw downloads and reference tables (default: ./data)
    BIOAGE_RUNS_DIR   root for run artefacts (default: ./runs)

The defaults sit next to the code in a source checkout (including an editable install). A regular install lives in
site-packages, which must never receive data, so there the defaults are ``data`` and ``runs`` in the directory the
command was started from.
"""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def default_root() -> Path:
    """Where ``data/`` and ``runs/`` go when no environment variable says otherwise."""
    return PROJECT_ROOT if (PROJECT_ROOT / "pyproject.toml").is_file() else Path.cwd()


def data_dir() -> Path:
    return Path(os.environ.get("BIOAGE_DATA_DIR", default_root() / "data"))


def runs_dir() -> Path:
    return Path(os.environ.get("BIOAGE_RUNS_DIR", default_root() / "runs"))


def datasets_dir() -> Path:
    return data_dir() / "datasets"


def raw_dir() -> Path:
    return data_dir() / "raw"


def reference_dir() -> Path:
    return data_dir() / "reference"


def cache_dir() -> Path:
    """Disposable caches of the optional online lookups and of the repository search layer."""
    return data_dir() / "cache"


def processed_dir() -> Path:
    """Tables written by the repository import layer."""
    return data_dir() / "processed"
