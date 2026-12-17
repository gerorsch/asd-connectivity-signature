"""PR-07 — testes do GeoScaffoldGNN: shapes, gradiente, edge_attr afeta saída, overfit-one-batch."""
from __future__ import annotations

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from sigma import config
from sigma.data.geometry import GeometryTools
from sigma.data.dataset import GeoDatasetTools
from sigma.models.gine import GeoScaffoldGNN


def _batch(S=8, N=20, F=4, seed=0):
    rng = np.random.default_rng(seed)
    pos = rng.standard_normal((N, 3)) * 30.0
    yeo = rng.integers(0, 4, size=N)
    scaffold = GeometryTools(k=5).build_scaffold(pos, yeo)
    feats = rng.standard_normal((S, N, F)).astype(np.float32)
    y = rng.integers(0, 2, size=S)
    sites = ["NYU"] * S
    ds = GeoDatasetTools().build(feats, scaffold, y, sites)
    loader = DataLoader(ds, batch_size=S, shuffle=False)
    return next(iter(loader)), F + 3


def test_forward_shape():
    batch, in_ch = _batch()
    model = GeoScaffoldGNN(in_channels=in_ch, hidden=32, n_layers=2)
    out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
    assert out.shape == (8, 2)


def test_gradient_flow():
    batch, in_ch = _batch()
    model = GeoScaffoldGNN(in_channels=in_ch, hidden=32, n_layers=2)
    out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
    loss = torch.nn.functional.cross_entropy(out, batch.y)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)


def test_edge_attr_affects_output():
    """Perturbar edge_attr muda os logits → o scaffold realmente condiciona o fluxo."""
    batch, in_ch = _batch()
    model = GeoScaffoldGNN(in_channels=in_ch, hidden=32, n_layers=2).eval()
    with torch.no_grad():
        a = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
        b = model(batch.x, batch.edge_index, batch.edge_attr * 0.0 + 0.5, batch.batch)
    assert not torch.allclose(a, b)


def test_overfit_one_batch():
    """Capacidade: o modelo deve memorizar um batch (loss → ~0)."""
    config.setup_determinism(0)
    batch, in_ch = _batch(S=8, seed=1)
    model = GeoScaffoldGNN(in_channels=in_ch, hidden=64, n_layers=3, dropout=0.0)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    model.train()
    final = None
    for _ in range(300):
        opt.zero_grad()
        out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
        loss = torch.nn.functional.cross_entropy(out, batch.y)
        loss.backward(); opt.step()
        final = float(loss)
    assert final < 0.05, f"não memorizou um batch (loss={final:.4f})"
