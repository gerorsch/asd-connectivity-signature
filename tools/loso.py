"""
Canonical Leave-One-Site-Out protocol (PR-02).

One deterministic source of truth for LOSO splits, so every model and baseline is evaluated
on identical folds. Site holdout guarantees zero site leakage (no subject from the test site
appears in training). A stratified validation split is carved from the TRAINING sites only,
for early stopping (never the test site — that would leak).
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np


def loso_splits(all_sites: Sequence[str]) -> List[Tuple[str, List[str]]]:
    """Return [(test_site, [train_sites...]), ...], one per site, deterministic (sorted)."""
    sites = sorted(set(all_sites))
    return [(s, [t for t in sites if t != s]) for s in sites]


def assert_no_site_leakage(train_sites: Sequence[str], test_site: str) -> None:
    if test_site in set(train_sites):
        raise AssertionError(f"site leakage: test site {test_site!r} present in training sites")


def assert_no_subject_leakage(train_site_of_subject: Sequence[str], test_site: str) -> None:
    """Subject-level guard: no training subject may come from the held-out site."""
    bad = [s for s in train_site_of_subject if s == test_site]
    if bad:
        raise AssertionError(f"{len(bad)} training subjects belong to held-out site {test_site!r}")


def stratified_val_indices(
    labels: Sequence[int], val_frac: float, seed: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic stratified train/val split over indices. Returns (train_idx, val_idx).

    Stratifies by label so val keeps class balance. Falls back to a plain split if a class is
    too small. No dependency on sklearn (kept light and reproducible).
    """
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        n_val = max(1, int(round(len(idx) * val_frac))) if len(idx) > 1 else 0
        val_idx.extend(idx[:n_val].tolist())
        train_idx.extend(idx[n_val:].tolist())
    train_idx = np.array(sorted(train_idx))
    val_idx = np.array(sorted(val_idx))
    return train_idx, val_idx
