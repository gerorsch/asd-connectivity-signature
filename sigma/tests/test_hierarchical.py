"""PR — testes da GNN hierárquica cérebro→população: shapes, gradiente nos 2 níveis, pop importa, overfit."""
from __future__ import annotations

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from sigma import config
from sigma.models.hierarchical import HierarchicalBrainPopGNN


def _brain_batch(n_subj=8, n_roi=12, node_in=10, edge_dim=3, seed=0, label_signal=None):
    """Batch de grafos de cérebro sintéticos (nós com features, arestas com edge_attr edge_dim)."""
    rng = np.random.default_rng(seed)
    # scaffold compartilhado (kNN simples)
    ei = []
    for i in range(n_roi):
        for j in range(n_roi):
            if i != j and (i + j) % 3 == 0:
                ei.append((i, j))
    ei = torch.tensor(ei, dtype=torch.long).t().contiguous()
    E = ei.shape[1]
    data_list = []
    for s in range(n_subj):
        x = torch.tensor(rng.standard_normal((n_roi, node_in)), dtype=torch.float)
        if label_signal is not None:
            x += float(label_signal[s])               # injeta sinal de classe nos nós
        ea = torch.tensor(rng.standard_normal((E, edge_dim)), dtype=torch.float).abs()
        data_list.append(Data(x=x, edge_index=ei, edge_attr=ea))
    return next(iter(DataLoader(data_list, batch_size=n_subj)))


def _pop_adj(n, seed=0):
    rng = np.random.default_rng(seed)
    A = rng.random((n, n)); A = (A + A.T) / 2
    np.fill_diagonal(A, 1.0)
    A = A / A.sum(1, keepdims=True)
    return torch.tensor(A, dtype=torch.float)


def test_forward_shape_with_pop():
    b = _brain_batch()
    A = _pop_adj(8)
    m = HierarchicalBrainPopGNN(node_in=10, edge_dim=3, brain_hidden=16, emb_dim=16, pop_hidden=16)
    out = m(b, A)
    assert out.shape == (8, 2)


def test_forward_without_pop():
    b = _brain_batch()
    m = HierarchicalBrainPopGNN(node_in=10, use_pop=False, brain_hidden=16, emb_dim=16)
    assert m(b, None).shape == (8, 2)


def test_gradient_flows_both_levels():
    b = _brain_batch()
    A = _pop_adj(8)
    m = HierarchicalBrainPopGNN(node_in=10, brain_hidden=16, emb_dim=16, pop_hidden=16)
    out = m(b, A)
    torch.nn.functional.cross_entropy(out, torch.randint(0, 2, (8,))).backward()
    brain_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.convs.parameters())
    pop_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.pop_lins.parameters())
    assert brain_grad and pop_grad                     # gradiente flui pelos DOIS níveis


def test_population_graph_affects_output():
    b = _brain_batch()
    m = HierarchicalBrainPopGNN(node_in=10, brain_hidden=16, emb_dim=16, pop_hidden=16).eval()
    with torch.no_grad():
        a = m(b, _pop_adj(8, seed=1))
        c = m(b, _pop_adj(8, seed=2))
    assert not torch.allclose(a, c)                    # a estrutura populacional muda a saída


def test_overfit_one_batch():
    config.setup_determinism(0)
    y = torch.randint(0, 2, (8,))
    b = _brain_batch(seed=1, label_signal=(y.numpy() * 3.0))   # sinal de classe nos nós
    A = _pop_adj(8)
    m = HierarchicalBrainPopGNN(node_in=10, brain_hidden=32, emb_dim=32, pop_hidden=32, dropout=0.0)
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    for _ in range(300):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(m(b, A), y)
        loss.backward(); opt.step()
    assert (m(b, A).argmax(1) == y).float().mean().item() > 0.9
