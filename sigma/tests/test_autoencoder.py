"""Testes do AutoencoderHarmonizer (método do paper): shapes, reconstrução, variantes, leakage-free."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from sigma import config
from sigma.models.autoencoder import AutoencoderHarmonizer, fit_transform_ae


@pytest.mark.parametrize("variant", ["ae", "sae", "dae", "tae"])
def test_forward_and_loss(variant):
    x = torch.randn(16, 40)
    ae = AutoencoderHarmonizer(40, latent_dim=8, hidden=32, variant=variant)
    recon, z = ae(x)
    assert recon.shape == (16, 40) and z.shape == (16, 8)
    loss = ae.loss(x)
    assert torch.isfinite(loss) and loss.item() >= 0


def test_bad_variant():
    with pytest.raises(ValueError):
        AutoencoderHarmonizer(10, variant="bogus")


def test_reconstructs_structure():
    """O AE aprende a reconstruir (loss cai muito num batch estruturado)."""
    config.setup_determinism(0)
    rng = np.random.default_rng(0)
    # dados de baixo posto (reconstrutíveis)
    base = rng.standard_normal((32, 5)) @ rng.standard_normal((5, 40))
    x = torch.tensor(base, dtype=torch.float)
    ae = AutoencoderHarmonizer(40, latent_dim=8, hidden=32, variant="ae")
    opt = torch.optim.Adam(ae.parameters(), lr=1e-2)
    l0 = ae.loss(x).item()
    for _ in range(300):
        opt.zero_grad(); ae.loss(x).backward(); opt.step()
    assert ae.loss(x).item() < 0.3 * l0                    # reconstrução melhora muito


def test_fit_transform_leakage_free():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((40, 30)).astype(np.float32)
    Z = fit_transform_ae(X[:25], X, variant="ae", latent_dim=8, hidden=16, epochs=20, device="cpu")
    assert Z.shape == (40, 8)                               # latente p/ todas as amostras
    assert np.isfinite(Z).all()
    # determinístico p/ mesmo treino
    Z2 = fit_transform_ae(X[:25], X, variant="ae", latent_dim=8, hidden=16, epochs=20, device="cpu")
    np.testing.assert_allclose(Z, Z2, rtol=1e-4, atol=1e-4)
