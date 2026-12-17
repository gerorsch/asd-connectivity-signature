"""PR-10 — testes das ablações de aresta e nó."""
from __future__ import annotations

import numpy as np
import pytest
import torch
from torch_geometric.loader import DataLoader

from sigma.data.geometry import GeometryTools
from sigma.data.dataset import GeoDatasetTools
from sigma.models.ablations import AblationGNN, build_ablation_model, EDGE_MODES


def _batch(S=6, N=16, F=4, seed=0):
    rng = np.random.default_rng(seed)
    pos = rng.standard_normal((N, 3)) * 30
    yeo = rng.integers(0, 3, size=N)
    scaffold = GeometryTools(k=4).build_scaffold(pos, yeo)
    feats = rng.standard_normal((S, N, F)).astype(np.float32)
    y = rng.integers(0, 2, size=S)
    ds = GeoDatasetTools().build(feats, scaffold, y, ["S0"] * S)
    batch = next(iter(DataLoader(ds, batch_size=S)))
    node_id = torch.arange(N).repeat(S)          # índice de ROI por nó no batch
    return batch, node_id, F + 3, N


@pytest.mark.parametrize("mode", EDGE_MODES)
def test_edge_modes_forward(mode):
    batch, node_id, in_ch, N = _batch()
    model = AblationGNN(in_ch, N, edge_mode=mode, hidden=16, n_layers=2)
    out = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
    assert out.shape == (6, 2)
    assert torch.isfinite(out).all()


def test_roi_embedding_adds_params_and_runs():
    batch, node_id, in_ch, N = _batch()
    base = AblationGNN(in_ch, N, edge_mode="gine", roi_embed=False)
    roi = AblationGNN(in_ch, N, edge_mode="gine", roi_embed=True, emb_dim=8)
    n_base = sum(p.numel() for p in base.parameters())
    n_roi = sum(p.numel() for p in roi.parameters())
    assert n_roi > n_base                                  # embedding adiciona parâmetros
    out = roi(batch.x, batch.edge_index, batch.edge_attr, batch.batch, node_id=node_id)
    assert out.shape == (6, 2)


def test_roi_embed_requires_node_id():
    batch, node_id, in_ch, N = _batch()
    roi = AblationGNN(in_ch, N, edge_mode="gine", roi_embed=True)
    with pytest.raises(ValueError):
        roi(batch.x, batch.edge_index, batch.edge_attr, batch.batch)   # sem node_id


def test_bad_edge_mode():
    with pytest.raises(ValueError):
        AblationGNN(7, 16, edge_mode="bogus")


def test_factory_dispatch():
    m = build_ablation_model(7, 16, edge_mode="nnconv", roi_embed=True)
    assert m.tag == "ablation_nnconv_roi"
