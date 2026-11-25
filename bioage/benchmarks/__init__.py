"""Reference ageing clocks (PhenoAge built in; DNAm clocks driven by user-supplied official coefficient tables)."""

from bioage.benchmarks.clocks import (
    CLOCKS,
    ClockCoefficientError,
    ClockUnavailable,
    CoefficientTable,
    PHENOAGE_REFERENCE,
    PHENOAGE_TABLE1,
    clock_status,
    evaluate_clock,
    phenoage,
)

__all__ = [
    "CLOCKS", "ClockCoefficientError", "ClockUnavailable", "CoefficientTable",
    "PHENOAGE_REFERENCE", "PHENOAGE_TABLE1", "clock_status", "evaluate_clock", "phenoage",
]
