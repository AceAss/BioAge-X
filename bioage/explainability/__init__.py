"""Explainability: attributions in years of predicted age, with the method always reported."""

from bioage.explainability.shap_engine import (
    GENE_ANNOTATIONS,
    Explanation,
    explain_pipeline,
    sampling_shapley,
)

__all__ = ["Explanation", "GENE_ANNOTATIONS", "explain_pipeline", "sampling_shapley"]
