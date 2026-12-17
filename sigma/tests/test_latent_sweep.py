"""Teste do PCA-sweep leakage-free: PCA ajustado só no treino do fold; sweep retorna dims + full."""
from __future__ import annotations

import numpy as np

from sigma.experiments.latent_sweep import LatentSweepTools


def _data(S=60, D=40, n_sites=3, seed=0):
    rng = np.random.default_rng(seed)
    sites = np.array([f"S{i % n_sites}" for i in range(S)])
    y = rng.integers(0, 2, S)
    w = rng.standard_normal(D)
    X = y[:, None] * w[None, :] * 1.2 + rng.standard_normal((S, D))   # sinal diagnóstico real
    return X, y, sites


def test_sweep_keys_and_ranges():
    X, y, sites = _data()
    res = LatentSweepTools(seed=0).sweep(X, y, sites, dims=[5, 10, 20])
    assert set(res.keys()) == {"full", 5, 10, 20}
    for k, (auc, probs) in res.items():
        assert 0.0 <= auc <= 1.0
        assert probs.shape == y.shape


def test_pca_recovers_signal():
    """Com sinal diagnóstico real, dx-AUC LOSO fica bem acima do acaso."""
    X, y, sites = _data(seed=1)
    auc_full, _ = LatentSweepTools(seed=0).loso_dx(X, y, sites, None)
    auc_pca, _ = LatentSweepTools(seed=0).loso_dx(X, y, sites, 10)
    assert auc_full > 0.7 and auc_pca > 0.7


def test_pca_is_leakage_free():
    """n_comp é limitado pelo tamanho do fold de treino (não usa o teste)."""
    X, y, sites = _data(S=30, n_sites=3)
    # pede 100 componentes mas cada treino tem ~20 amostras → não deve quebrar
    auc, probs = LatentSweepTools(seed=0).loso_dx(X, y, sites, 100)
    assert np.isfinite(auc)
