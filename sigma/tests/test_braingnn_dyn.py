"""Testes do Track B: extrator dinâmico + BrainGNNDyn (features de aresta usadas, learn_edges, overfit)."""
from __future__ import annotations

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from sigma import config
from sigma.experiments.dynamic_data import build_dynamic, make_dynamic_dataset, _windows_corr, _dyn_features
from sigma.models.braingnn_dyn import BrainGNNDyn


def _data(B=10, R=24, seed=0, label_signal=None):
    rng = np.random.default_rng(seed)
    ts = [rng.standard_normal((120, R)).astype(np.float32) for _ in range(B)]
    y = rng.integers(0, 2, B)
    mean, var, persist = (np.stack(a) for a in zip(*[_dyn_features(_windows_corr(t, 20, 0.25)) for t in ts]))
    if label_signal is not None:
        mean = mean + label_signal[:, None, None]
    b = next(iter(DataLoader(make_dynamic_dataset(mean, var, persist, y, k=6), batch_size=B)))
    return b, torch.tensor(y), R


def test_dyn_features_shapes_and_diag():
    rng = np.random.default_rng(0)
    win = _windows_corr(rng.standard_normal((120, 15)).astype(np.float32), 20, 0.25)
    assert win.shape[0] >= 3 and win.shape[1:] == (15, 15)
    m, v, p = _dyn_features(win)
    for arr in (m, v, p):
        assert arr.shape == (15, 15)
        assert np.allclose(np.diagonal(arr), 0)              # diagonal limpa
    assert (v >= 0).all()                                    # variância não-negativa


def test_edge_attr_is_3dim():
    b, y, R = _data()
    assert b.edge_attr.shape[1] == 3                          # [média, variância, persistência]


def test_forward_shapes():
    b, y, R = _data()
    m = BrainGNNDyn(indim=R, R=R)
    out = m(b.x, b.edge_index, b.batch, b.edge_attr, b.pos)
    assert out[0].shape == (10, 2)


def test_edge_features_affect_output():
    """Mudar as features dinâmicas de aresta muda a saída → a dinâmica realmente entra no message passing."""
    b, y, R = _data()
    m = BrainGNNDyn(indim=R, R=R)
    torch.manual_seed(0)
    o1 = m(b.x, b.edge_index, b.batch, b.edge_attr, b.pos)[0]
    ea2 = b.edge_attr.clone(); ea2[:, 1:] += 2.0             # perturba var+persist
    o2 = m(b.x, b.edge_index, b.batch, ea2, b.pos)[0]
    assert not torch.allclose(o1, o2)


def test_learn_edges_path():
    b, y, R = _data()
    m = BrainGNNDyn(indim=R, R=R, learn_edges=True)
    out = m(b.x, b.edge_index, b.batch, b.edge_attr, b.pos)
    assert out[0].shape == (10, 2)
    assert m.edge_mode == "feat_mlp"                    # learn_edges → feat_mlp (back-compat)


def test_edge_modes_and_gate_l1():
    b, y, R = _data()
    for mode in ["feat_linear", "feat_mlp", "nodes_only", "gated"]:
        m = BrainGNNDyn(indim=R, R=R, edge_mode=mode)
        assert m(b.x, b.edge_index, b.batch, b.edge_attr, b.pos)[0].shape == (10, 2)
    g = BrainGNNDyn(indim=R, R=R, edge_mode="gated")
    g(b.x, b.edge_index, b.batch, b.edge_attr, b.pos)
    assert g.gate_l1.item() > 0                          # gate L1 ativo no modo gated


def test_overfit_one_batch():
    config.setup_determinism(0)
    y = np.random.default_rng(1).integers(0, 2, 10)
    b, yt, R = _data(B=10, R=24, seed=1, label_signal=(y * 1.5).astype(np.float32))
    m = BrainGNNDyn(indim=R, R=R, dropout=0.0)
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    for _ in range(250):
        opt.zero_grad()
        out = m(b.x, b.edge_index, b.batch, b.edge_attr, b.pos)[0]
        torch.nn.functional.nll_loss(out, yt).backward(); opt.step()
    acc = (m(b.x, b.edge_index, b.batch, b.edge_attr, b.pos)[0].argmax(1) == yt).float().mean()
    assert acc.item() > 0.9
