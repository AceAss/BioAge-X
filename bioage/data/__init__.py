"""Data layer: dataset container, real-data loaders (NHANES, GEO), simulators and catalogue."""

from bioage.data.schema import (
    KIND_REAL, KIND_SYNTHETIC, KIND_UPLOAD, Dataset, Provenance,
)

__all__ = ["Dataset", "Provenance", "KIND_REAL", "KIND_SYNTHETIC", "KIND_UPLOAD"]
