"""PR-05 — testes do scaffold geométrico: invariância (cego a sujeito), undirected, edge_attr, conectividade."""
from __future__ import annotations

import numpy as np
import torch

from sigma.data.geometry import GeometryTools


def _toy(n=40, seed=0):
    rng = np.random.default_rng(seed)
    pos = rng.standard_normal((n, 3)) * 30.0
    yeo = rng.integers(0, 5, size=n)
    return pos, yeo


def test_scaffold_invariant_to_subject():
    """Mesmos pos/yeo → scaffold IDÊNTICO (não depende de sinal por sujeito)."""
    pos, yeo = _toy()
    g = GeometryTools(k=8, sigma=20.0)
    a = g.build_scaffold(pos, yeo)
    b = g.build_scaffold(pos, yeo)
    assert torch.equal(a.edge_index, b.edge_index)
    assert torch.allclose(a.edge_attr, b.edge_attr)


def test_undirected():
    pos, yeo = _toy()
    d = GeometryTools(k=8).build_scaffold(pos, yeo)
    e = {(int(i), int(j)) for i, j in d.edge_index.t()}
    for i, j in e:
        assert (j, i) in e                      # simétrico


def test_edge_attr_ranges():
    pos, yeo = _toy()
    d = GeometryTools(k=8, sigma=20.0).build_scaffold(pos, yeo)
    assert d.edge_attr.shape == (d.edge_index.shape[1], 2)
    gauss, same = d.edge_attr[:, 0], d.edge_attr[:, 1]
    assert (gauss > 0).all() and (gauss <= 1.0 + 1e-6).all()
    assert set(same.unique().tolist()) <= {0.0, 1.0}


def test_no_isolated_nodes():
    pos, yeo = _toy(n=40)
    d = GeometryTools(k=8).build_scaffold(pos, yeo)
    deg = torch.bincount(d.edge_index[0], minlength=40)
    assert (deg > 0).all()                      # nenhum nó isolado


def test_same_yeo_edges_present():
    """Dois nós da mesma rede Yeo ficam conectados mesmo distantes (aresta same-Yeo)."""
    pos = np.array([[0, 0, 0], [100, 100, 100], [1, 1, 1]], dtype=float)  # 0 e 1 longe
    yeo = np.array([0, 0, 1])                    # 0 e 1 mesma rede
    d = GeometryTools(k=1, sigma=20.0, add_yeo_edges=True).build_scaffold(pos, yeo)
    e = {(int(i), int(j)) for i, j in d.edge_index.t()}
    assert (0, 1) in e and (1, 0) in e           # conectados apesar da distância


def test_yeo_toggle_off():
    pos = np.array([[0, 0, 0], [100, 100, 100], [1, 1, 1]], dtype=float)
    yeo = np.array([0, 0, 1])
    d = GeometryTools(k=1, add_yeo_edges=False).build_scaffold(pos, yeo)
    e = {(int(i), int(j)) for i, j in d.edge_index.t()}
    assert (0, 1) not in e                        # sem aresta same-Yeo, os distantes não ligam
