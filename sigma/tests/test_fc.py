"""PR-03 — testes das features FC (baseline)."""
from __future__ import annotations

import numpy as np

from sigma.features.fc import FcFeatureTools


def test_fc_matrix_symmetric():
    rng = np.random.default_rng(0)
    ts = rng.standard_normal((100, 6))
    fc = FcFeatureTools().fc_matrix(ts)
    assert fc.shape == (6, 6)
    np.testing.assert_allclose(fc, fc.T, atol=1e-5)
    np.testing.assert_allclose(np.diag(fc), np.ones(6), atol=1e-4)


def test_vectorize_upper_triangle():
    fc = np.arange(16).reshape(4, 4).astype(float)
    v = FcFeatureTools.vectorize(fc)
    assert v.shape == (4 * 3 // 2,)              # 6
    assert v.tolist() == [1.0, 2.0, 3.0, 6.0, 7.0, 11.0]


def test_extract_shape():
    rng = np.random.default_rng(1)
    ts = rng.standard_normal((3, 80, 10)).astype(np.float32)
    X = FcFeatureTools().extract(ts)
    assert X.shape == (3, 10 * 9 // 2)          # (S, 45)
    assert np.isfinite(X).all()
