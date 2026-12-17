"""Teste da harmonização (direção B): ComBat leakage-free reduz site-AUC preservando dx-AUC.

Sintético: sinal de diagnóstico REAL (compartilhado entre sites) + deslocamento aditivo POR SITE
(viés). ComBat leakage-free deve remover o deslocamento de site (site-AUC ↓) sem matar o dx (dx-AUC ~).
"""
from __future__ import annotations

import numpy as np

from sigma.experiments.harmonize import HarmonizationTools


def _planted(n_sites=5, n_per=40, D=30, seed=0):
    rng = np.random.default_rng(seed)
    S = n_sites * n_per
    sites = np.array([f"S{i // n_per}" for i in range(S)])
    y = rng.integers(0, 2, size=S)
    # sinal de diagnóstico (mesma direção em todos os sites)
    w = rng.standard_normal(D)
    X = y[:, None] * w[None, :] * 1.5 + 0.5 * rng.standard_normal((S, D))
    # viés ADITIVO por site (offset multiplicativo de escala também)
    for k in range(n_sites):
        m = np.array([int(s[1:]) for s in sites]) == k
        X[m] += rng.standard_normal(D) * 3.0          # shift forte por site
    return X.astype(float), y, sites


def test_leakfree_preserves_dx():
    """Mecânica: leakfree NÃO degrada o diagnóstico (remove viés sem matar sinal compartilhado)."""
    X, y, sites = _planted(seed=1)
    res = HarmonizationTools(seed=0).evaluate(X, y, sites)
    assert res["leakfree"]["dx_auc"] >= res["none"]["dx_auc"] - 0.05


def test_leaky_removes_site_effect():
    """Sanidade do ComBat: o modo 'leaky' (vê o site de teste) REMOVE o viés → site-AUC despenca.
    Prova que a remoção funciona; se 'leakfree' (honesto) também reduz é a QUESTÃO EMPÍRICA (dado real).
    """
    X, y, sites = _planted(seed=1)
    res = HarmonizationTools(seed=0).evaluate(X, y, sites)
    assert res["leaky"]["site_auc"] < res["none"]["site_auc"] - 0.2


def test_modes_present_and_finite():
    X, y, sites = _planted(seed=2)
    res = HarmonizationTools(seed=0).evaluate(X, y, sites)
    for m in ("none", "leakfree", "leaky"):
        assert 0.0 <= res[m]["dx_auc"] <= 1.0
        assert 0.0 <= res[m]["site_auc"] <= 1.0
        assert res[m]["probs"].shape == y.shape
