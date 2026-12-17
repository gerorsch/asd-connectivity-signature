"""Testes do BR-Net: corr², forward, e que o schedule min-max REMOVE idade do embedding (independência)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.loader import DataLoader

from sigma import config
from sigma.experiments.dynamic_data import _windows_corr, _dyn_features, make_dynamic_dataset
from sigma.models.brnet import BRNet, corr2


def test_corr2_properties():
    x = torch.randn(64)
    assert torch.allclose(corr2(x, x), torch.tensor(1.0), atol=1e-4)        # corr²(x,x)=1
    assert torch.allclose(corr2(x, 3 * x + 1), torch.tensor(1.0), atol=1e-4)  # invariante a escala/shift
    a, b = torch.randn(2000), torch.randn(2000)
    assert corr2(a, b).item() < 0.05                                         # independentes ≈ 0


def _batch(B=12, R=20, seed=0):
    rng = np.random.default_rng(seed)
    ts = [rng.standard_normal((120, R)).astype(np.float32) for _ in range(B)]
    y = rng.integers(0, 2, B)
    m, v, p = (np.stack(a) for a in zip(*[_dyn_features(_windows_corr(t, 20, 0.25)) for t in ts]))
    b = next(iter(DataLoader(make_dynamic_dataset(m, v, p, y, k=8), batch_size=B)))
    sex = torch.randint(0, 2, (B, 1)).float()
    return b, torch.tensor(y), sex, R


def test_forward_shapes():
    b, y, sex, R = _batch()
    m = BRNet(R=R, indim=R)
    out = m(b.x, b.edge_index, b.batch, b.edge_attr, b.pos, sex=sex)
    assert out["logits"].shape == (12, 2)
    assert out["age_pred"].shape == (12,)
    assert out["z"].shape == (12, m.z_dim)


def test_adversarial_reduces_age_corr():
    """Idade INJETADA nas features → com λ>0 o FE a apaga (corr² baixo); com λ=0 o BP a lê (corr² alto)."""
    B, R = 48, 20
    rng = np.random.default_rng(2)
    age = torch.tensor(rng.standard_normal(B).astype(np.float32))
    ts = [rng.standard_normal((120, R)).astype(np.float32) for _ in range(B)]
    yv = rng.integers(0, 2, B)
    m_, v_, p_ = (np.stack(a) for a in zip(*[_dyn_features(_windows_corr(t, 20, 0.25)) for t in ts]))
    m_inj = (m_ + age.numpy()[:, None, None]).astype(np.float32)   # injeta idade no perfil de FC
    b = next(iter(DataLoader(make_dynamic_dataset(m_inj, v_, p_, yv, k=8), batch_size=B)))
    sex = torch.zeros(B, 1); yt = torch.tensor(yv)

    def train(lam):
        config.setup_determinism(0); torch.manual_seed(0)
        m = BRNet(R=R, indim=R, dropout=0.0)
        om = torch.optim.Adam(list(m.fe.parameters()) + list(m.clf.parameters()), lr=1e-2)
        ob = torch.optim.Adam(m.bp.parameters(), lr=1e-2)
        for _ in range(200):
            z, s1, s2 = m.embed(b.x, b.edge_index, b.batch, b.edge_attr, b.pos)
            ob.zero_grad(); (-corr2(age, m.predict_age(z.detach()))).backward(); ob.step()
            loss = F.nll_loss(m.classify(z, sex), yt) + lam * corr2(age, m.predict_age(z))
            om.zero_grad(); loss.backward(); om.step()
        m.eval()
        with torch.no_grad():
            z, _, _ = m.embed(b.x, b.edge_index, b.batch, b.edge_attr, b.pos)
        return corr2(age, m.predict_age(z)).item()

    assert train(5.0) < train(0.0) - 0.05                    # normalização reduz a decodabilidade de idade
