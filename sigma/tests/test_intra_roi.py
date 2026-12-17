"""PR-02 — testes dos extratores intra-ROI. Foco: adimensionalidade da família FORMA."""
from __future__ import annotations

import numpy as np
import pytest

from sigma.features.intra_roi import IntraRoiFeatureTools


@pytest.fixture(scope="module")
def fx():
    return IntraRoiFeatureTools(tr=2.0)


def _pink(n, rng):
    """Ruído 1/f (pink) por filtragem espectral de ruído branco."""
    white = rng.standard_normal(n)
    f = np.fft.rfftfreq(n)
    f[0] = f[1]
    spec = np.fft.rfft(white) / np.sqrt(f)     # 1/f^(1/2) em amplitude → 1/f em potência
    return np.fft.irfft(spec, n=n)


# ── ADIMENSIONALIDADE (o teste central) ──────────────────────────────────────
def test_shape_invariant_to_affine(fx):
    rng = np.random.default_rng(1)
    x = _pink(256, rng)
    base = fx.shape_vector(x)
    scaled = fx.shape_vector(3.7 * x)            # reescala multiplicativa
    shifted = fx.shape_vector(2.0 * x + 5.0)     # escala + offset
    np.testing.assert_allclose(base, scaled, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(base, shifted, rtol=1e-4, atol=1e-4)


def test_amplitude_NOT_invariant(fx):
    """Família AMPLITUDE deve mudar com a escala (prova que as famílias são distintas)."""
    rng = np.random.default_rng(2)
    x = rng.standard_normal(256)
    a1 = fx.amplitude_vector(x)
    a2 = fx.amplitude_vector(2.0 * x)
    assert not np.allclose(a1, a2)               # variância escala por 4
    np.testing.assert_allclose(a2[1], 4.0 * a1[1], rtol=1e-6)  # var(2x)=4 var(x)


# ── Propriedades sintéticas conhecidas ───────────────────────────────────────
def test_aperiodic_slope_pink_gt_white(fx):
    rng = np.random.default_rng(3)
    white = rng.standard_normal(512)
    pink = _pink(512, rng)
    assert fx.aperiodic_slope(pink) > fx.aperiodic_slope(white)


def test_hurst_randomwalk_gt_white(fx):
    rng = np.random.default_rng(4)
    white = rng.standard_normal(512)
    walk = np.cumsum(rng.standard_normal(512))   # DFA ~1.5 vs ~0.5 do ruído branco
    assert fx.hurst_dfa(walk) > fx.hurst_dfa(white)


def test_constant_entropy_minimal(fx):
    assert fx.sample_entropy(np.ones(200)) == 0.0
    assert fx.hurst_dfa(np.ones(200)) == 0.0
    v = fx.shape_vector(np.full(200, 3.3))
    assert np.all(np.isfinite(v))                # degenerado não quebra


# ── Extração em lote ─────────────────────────────────────────────────────────
def test_extract_shapes(fx):
    rng = np.random.default_rng(5)
    ts = rng.standard_normal((3, 128, 4)).astype(np.float32)   # (S,T,N)
    shape = fx.extract(ts, "shape")
    amp = fx.extract(ts, "amplitude")
    assert shape.shape == (3, 4, len(fx.shape_names()))
    assert amp.shape == (3, 4, 3)
    assert np.isfinite(shape).all() and np.isfinite(amp).all()


def test_extract_bad_family(fx):
    with pytest.raises(ValueError):
        fx.extract(np.zeros((1, 10, 2)), "bogus")
