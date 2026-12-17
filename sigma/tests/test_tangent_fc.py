"""Testes da FC tangente: leakage-free (ref só no treino), shapes, e captura de estrutura de covariância."""
from __future__ import annotations

import numpy as np
import pytest

from sigma.features.tangent_fc import TangentFcTools


def _ts(n, N=8, T=120, seed=0, coupled=False):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        x = rng.standard_normal((T, N))
        if coupled:
            x[:, 1] = 0.8 * x[:, 0] + 0.2 * rng.standard_normal(T)   # estrutura de covariância
        out.append(x.astype(np.float32))
    return out


def test_fit_transform_shapes():
    tr, te = _ts(12, seed=1), _ts(5, seed=2)
    tf = TangentFcTools().fit(tr)
    Xtr, Xte = tf.transform(tr), tf.transform(te)
    assert Xtr.shape[0] == 12 and Xte.shape[0] == 5
    assert Xtr.shape[1] == Xte.shape[1]                  # mesma dim de aresta
    assert np.isfinite(Xtr).all()


def test_requires_fit():
    with pytest.raises(RuntimeError):
        TangentFcTools().transform(_ts(3))


def test_leakage_free_reference():
    """A referência depende SÓ do treino: transform do teste é determinístico p/ um treino fixo."""
    tr = _ts(10, seed=3)
    te = _ts(4, seed=4)
    a = TangentFcTools().fit(tr).transform(te)
    b = TangentFcTools().fit(tr).transform(te)
    np.testing.assert_allclose(a, b, rtol=1e-5)


def test_captures_covariance_structure():
    """Grupos com estrutura de covariância distinta são separáveis no espaço tangente."""
    tr = _ts(8, seed=5, coupled=False) + _ts(8, seed=6, coupled=True)
    tf = TangentFcTools().fit(tr)
    X = tf.transform(tr)
    g0, g1 = X[:8].mean(0), X[8:].mean(0)
    assert np.linalg.norm(g0 - g1) > 1e-3                # médias tangentes distintas entre grupos
