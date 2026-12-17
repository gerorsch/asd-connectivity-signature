"""Adaptador fino do LOSO splitter do MOSAIC (tools/loso.py) — reuso, não reescrita (PR-00).

Fonte única de verdade para os splits LOSO, garantindo que GeoScaffold e baselines sejam avaliados
nos folds idênticos. Apenas re-exporta; a lógica vive no MOSAIC.
"""
from __future__ import annotations

from sigma._reuse import ensure_reuse_on_path

ensure_reuse_on_path()

from tools.loso import (  # noqa: E402,F401
    loso_splits,
    assert_no_site_leakage,
    assert_no_subject_leakage,
    stratified_val_indices,
)

__all__ = [
    "loso_splits",
    "assert_no_site_leakage",
    "assert_no_subject_leakage",
    "stratified_val_indices",
]
