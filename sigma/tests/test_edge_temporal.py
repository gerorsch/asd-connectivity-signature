"""Testes do EdgeTemporalNet: forward, co-flutuação≈Pearson, gate, edge-MP, overfit-one-batch."""
from __future__ import annotations

import numpy as np
import torch

from sigma import config
from sigma.models.edge_temporal import EdgeTemporalNet


def _edges(N, M, seed=0):
    rng = np.random.default_rng(seed)
    iu = np.triu_indices(N, k=1)
    sel = rng.choice(len(iu[0]), size=M, replace=False)
    return torch.tensor(iu[0][sel]), torch.tensor(iu[1][sel])


def test_coflutuacao_mean_is_pearson():
    """A média temporal de x_i·x_j (séries z-scored) = correlação de Pearson FC_ij."""
    rng = np.random.default_rng(1); N, L = 10, 200
    ts = rng.standard_normal((N, L)).astype(np.float32)
    ts = (ts - ts.mean(1, keepdims=True)) / (ts.std(1, keepdims=True) + 1e-8)
    i, j = 2, 5
    coflut_mean = (ts[i] * ts[j]).mean()
    pearson = np.corrcoef(ts[i], ts[j])[0, 1]
    assert abs(coflut_mean - pearson) < 1e-3


def test_forward_and_gate():
    N, M, L, B = 12, 20, 116, 8
    src, dst = _edges(N, M)
    m = EdgeTemporalNet(N, src, dst, d=16, n_demo=1)
    ts = torch.randn(B, N, L); demo = torch.randn(B, 1)
    out, g = m(ts, demo)
    assert out.shape == (B, 2)
    assert g.shape == (B, M) and (g >= 0).all() and (g <= 1).all()      # máscara em [0,1]


def test_edge_mp_path():
    N, M, L, B = 12, 20, 116, 8
    src, dst = _edges(N, M)
    m = EdgeTemporalNet(N, src, dst, d=16, n_demo=0, mp_layers=2)        # Modelo 3
    out, g = m(torch.randn(B, N, L))
    assert out.shape == (B, 2)


def test_group_subject_gate():
    """α_ij (grupo) e o componente de sujeito ambos movem a máscara."""
    N, M, L, B = 12, 16, 116, 6
    src, dst = _edges(N, M)
    m = EdgeTemporalNet(N, src, dst, d=16, n_demo=0)
    ts = torch.randn(B, N, L)
    g1 = m(ts)[1]
    with torch.no_grad():
        m.alpha[0] += 10.0                                              # mexe o gate de grupo
    g2 = m(ts)[1]
    assert not torch.allclose(g1[:, 0], g2[:, 0])


def test_embed_matches_forward_readout():
    """embed(ts) deve ser EXATAMENTE o H que o forward concatena c/ demo e passa na cabeça (fonte única)."""
    N, M, L, B = 12, 20, 116, 5
    src, dst = _edges(N, M)
    m = EdgeTemporalNet(N, src, dst, d=16, n_demo=1, readout="edge").eval()
    ts = torch.randn(B, N, L)
    H_embed = m.embed(ts)                        # (B, M)
    with torch.no_grad():
        H_ro, _ = m._readout(ts)                 # o mesmo H que forward usa
    assert H_embed.shape == (B, M)
    assert torch.allclose(H_embed, H_ro)


def test_overfit_one_batch():
    config.setup_determinism(0)
    N, M, L, B = 12, 24, 116, 10
    src, dst = _edges(N, M, seed=2)
    rng = np.random.default_rng(3)
    y = torch.tensor(rng.integers(0, 2, B))
    ts = torch.tensor(rng.standard_normal((B, N, L)).astype(np.float32))
    ts = ts + (y.float()[:, None, None] * 1.5)                          # sinal de classe nas séries
    m = EdgeTemporalNet(N, src, dst, d=16, n_demo=0, dropout=0.0)
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    for _ in range(300):
        opt.zero_grad()
        loss = torch.nn.functional.nll_loss(m(ts)[0], y)
        loss.backward(); opt.step()
    acc = (m(ts)[0].argmax(1) == y).float().mean()
    assert acc.item() > 0.9
