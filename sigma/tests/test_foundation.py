"""PR-00 — testes da fundação: determinismo, reuso do LOSO/stats do MOSAIC, folds disjuntos."""
from __future__ import annotations

import numpy as np
import torch

from sigma import config
from sigma.eval import loso, stats


# ── Determinismo ─────────────────────────────────────────────────────────────
def test_seed_reproducible():
    config.setup_determinism(123)
    a = torch.randn(64)
    config.setup_determinism(123)
    b = torch.randn(64)
    assert torch.equal(a, b)

    config.setup_determinism(123)
    c = np.random.rand(64)
    config.setup_determinism(123)
    d = np.random.rand(64)
    assert np.array_equal(c, d)


def test_distinct_seeds_differ():
    config.setup_determinism(1)
    a = torch.randn(64)
    config.setup_determinism(2)
    b = torch.randn(64)
    assert not torch.equal(a, b)


# ── Reuso do LOSO do MOSAIC ──────────────────────────────────────────────────
def test_loso_splits_disjoint_and_complete():
    sites = ["NYU", "UCLA", "UM", "USM"]
    splits = loso.loso_splits(sites)
    assert len(splits) == len(sites)  # uma fold por site
    seen_test = set()
    for test_site, train_sites in splits:
        assert test_site not in train_sites          # sem vazamento de site
        assert set(train_sites) | {test_site} == set(sites)  # cobre todos
        assert len(set(train_sites)) == len(sites) - 1
        seen_test.add(test_site)
    assert seen_test == set(sites)                     # cada site é teste exatamente 1x


def test_loso_splits_deterministic():
    sites = ["B", "A", "C"]
    assert loso.loso_splits(sites) == loso.loso_splits(sites)


def test_no_site_leakage_guard():
    loso.assert_no_site_leakage(["A", "B"], "C")       # ok
    import pytest
    with pytest.raises(AssertionError):
        loso.assert_no_site_leakage(["A", "C"], "C")   # vazamento detectado


# ── Reuso da estatística do MOSAIC ───────────────────────────────────────────
def test_stats_reuse_callable():
    reject, q = stats.benjamini_hochberg([0.001, 0.2, 0.04, 0.9])
    assert len(reject) == 4 and len(q) == 4
    assert reject[0] and not reject[3]                 # menor p rejeita, maior não
    point, lo, hi = stats.bootstrap_ci([0.7, 0.72, 0.69, 0.71, 0.68], n_boot=200)
    assert lo <= point <= hi


# ── Config sanidade ──────────────────────────────────────────────────────────
def test_config_invariants():
    assert config.N_PARCELS == 400
    assert config.YEO_N == 17
    assert config.FD_THRESH == 0.2
    assert config.DENOISE_PRIMARY == "nofilt_noglobal"
    assert config.ASD_LOSO_ROOT.exists()               # reuso aponta p/ projeto existente
