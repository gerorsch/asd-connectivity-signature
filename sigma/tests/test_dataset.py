"""PR-06 — testes do dataset PyG: shapes, scaffold compartilhado, batching, só x varia."""
from __future__ import annotations

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from sigma.data.geometry import GeometryTools
from sigma.data.dataset import GeoDatasetTools


def _setup(S=5, N=20, F=4, seed=0):
    rng = np.random.default_rng(seed)
    pos = rng.standard_normal((N, 3)) * 30.0
    yeo = rng.integers(0, 4, size=N)
    scaffold = GeometryTools(k=5).build_scaffold(pos, yeo)
    feats = rng.standard_normal((S, N, F)).astype(np.float32)
    y = rng.integers(0, 2, size=S)
    sites = ["NYU", "UM", "NYU", "USM", "UM"][:S]
    ds = GeoDatasetTools().build(feats, scaffold, y, sites)
    return ds, scaffold, feats, N, F


def test_dataset_len_and_node_shape():
    ds, scaffold, feats, N, F = _setup()
    assert len(ds) == 5
    assert ds.n_feat == F
    d0 = ds[0]
    assert d0.x.shape == (N, F + 3)             # features ⊕ pos(3)
    assert d0.y.shape == (1,)


def test_scaffold_shared_across_subjects():
    ds, scaffold, feats, N, F = _setup()
    assert torch.equal(ds[0].edge_index, scaffold.edge_index)
    assert torch.equal(ds[0].edge_index, ds[3].edge_index)   # mesmo grafo
    assert torch.allclose(ds[0].edge_attr, ds[3].edge_attr)


def test_only_x_features_vary():
    ds, scaffold, feats, N, F = _setup()
    # colunas de posição (últimas 3) idênticas entre sujeitos; features diferem
    assert torch.allclose(ds[0].x[:, F:], ds[1].x[:, F:])
    assert not torch.allclose(ds[0].x[:, :F], ds[1].x[:, :F])


def test_node_features_match_input():
    ds, scaffold, feats, N, F = _setup()
    np.testing.assert_allclose(ds[2].x[:, :F].numpy(), feats[2], rtol=1e-5)


def test_batching():
    ds, scaffold, feats, N, F = _setup()
    loader = DataLoader(ds, batch_size=3, shuffle=False)
    batch = next(iter(loader))
    assert batch.x.shape == (3 * N, F + 3)
    assert batch.y.shape == (3,)
    assert batch.batch.max().item() == 2        # 3 grafos no batch
    assert batch.num_graphs == 3
