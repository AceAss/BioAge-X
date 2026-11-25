"""Evaluation: statistics, the validation protocol, leakage audit and external validation."""

from bioage.evaluation.external import covariate_shift, external_validation
from bioage.evaluation.leakage import DataLeakageDetector, audit_dataset
from bioage.evaluation.protocol import (
    RunCancelled,
    ValidationBlocked,
    ValidationConfig,
    ValidationResult,
    make_splits,
    run_validation,
)

__all__ = [
    "DataLeakageDetector", "RunCancelled", "ValidationBlocked", "ValidationConfig", "ValidationResult",
    "audit_dataset", "covariate_shift", "external_validation", "make_splits", "run_validation",
]
