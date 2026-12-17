"""Adaptador fino da estatística do MOSAIC (tools/stats.py) — reuso, não reescrita (PR-00).

Re-exporta: Nadeau-Bengio corrected resampled t-test, DeLong (AUC pareado), bootstrap CI,
Benjamini-Hochberg (BH-FDR) e Cohen's d. A família de testes de ablação é controlada por BH-FDR.
"""
from __future__ import annotations

from sigma._reuse import ensure_reuse_on_path

ensure_reuse_on_path()

from tools.stats import (  # noqa: E402,F401
    corrected_resampled_ttest,
    delong_roc_test,
    bootstrap_ci,
    benjamini_hochberg,
    cohens_d,
)

__all__ = [
    "corrected_resampled_ttest",
    "delong_roc_test",
    "bootstrap_ci",
    "benjamini_hochberg",
    "cohens_d",
]
