"""Testes do BrainGNNDemo: forward/embedding, concat demo muda saída, adversário, overfit-one-batch."""
from __future__ import annotations

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from sigma import config
from sigma.experiments.braingnn_data import _connectomes, make_dataset
from sigma.models.braingnn_demo import BrainGNNDemo, DemoMLP


def _batch(B=10, R=24, seed=0, label_signal=None):
    rng = np.random.default_rng(seed)
    ts = [rng.standard_normal((120, R)).astype(np.float32) for _ in range(B)]
    y = rng.integers(0, 2, B)
    fc, pc = _connectomes(ts)
    if label_signal is not None:
        fc = fc + label_signal[:, None, None]
    b = next(iter(DataLoader(make_dataset(fc, pc, y, k=6), batch_size=B)))
    demo = torch.tensor(rng.standard_normal((B, 2)), dtype=torch.float32)
    return b, torch.tensor(y), demo, R


def test_forward_and_embedding_shape():
    b, y, demo, R = _batch()
    m = BrainGNNDemo(indim=R, R=R, n_demo=2)
    out = m(b.x, b.edge_index, b.batch, b.edge_attr, b.pos, demo=demo)
    assert out["logits"].shape == (10, 2)
    assert out["z"].shape == (10, m.embed_dim)           # embedding exposto p/ ComBat
    assert out["adv"] is None                            # sem adversário por padrão


def test_demo_changes_output():
    b, y, demo, R = _batch()
    m = BrainGNNDemo(indim=R, R=R, n_demo=2)
    o1 = m(b.x, b.edge_index, b.batch, b.edge_attr, b.pos, demo=demo)["logits"]
    o2 = m(b.x, b.edge_index, b.batch, b.edge_attr, b.pos, demo=demo + 3.0)["logits"]
    assert not torch.allclose(o1, o2)                    # a demografia entra de fato na cabeça


def test_adversary_shapes():
    b, y, demo, R = _batch()
    m = BrainGNNDemo(indim=R, R=R, n_demo=2, adv_sites=5)
    out = m(b.x, b.edge_index, b.batch, b.edge_attr, b.pos, demo=demo, adv_lambd=1.0)
    assert out["adv"].shape == (10, 5)                   # cabeça adversária de site


def test_embedding_invariant_to_demo():
    """z é só do grafo — NÃO depende da demografia (a demografia só entra na cabeça)."""
    b, y, demo, R = _batch()
    m = BrainGNNDemo(indim=R, R=R, n_demo=2)
    z1 = m(b.x, b.edge_index, b.batch, b.edge_attr, b.pos, demo=demo)["z"]
    z2 = m(b.x, b.edge_index, b.batch, b.edge_attr, b.pos, demo=demo + 5.0)["z"]
    assert torch.allclose(z1, z2)


def test_overfit_one_batch():
    config.setup_determinism(0)
    y = np.random.default_rng(1).integers(0, 2, 10)
    b, yt, demo, R = _batch(B=10, R=24, seed=1, label_signal=(y * 1.5).astype(np.float32))
    m = BrainGNNDemo(indim=R, R=R, n_demo=2, dropout=0.0)
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    for _ in range(250):
        opt.zero_grad()
        out = m(b.x, b.edge_index, b.batch, b.edge_attr, b.pos, demo=demo)["logits"]
        loss = torch.nn.functional.nll_loss(out, yt)
        loss.backward(); opt.step()
    acc = (m(b.x, b.edge_index, b.batch, b.edge_attr, b.pos, demo=demo)["logits"].argmax(1) == yt).float().mean()
    assert acc.item() > 0.9
