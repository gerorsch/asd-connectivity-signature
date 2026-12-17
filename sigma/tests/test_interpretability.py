"""PR-11/12 — testes de atribuição→Yeo, enriquecimento e geração de figuras."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader

from sigma.data.geometry import GeometryTools
from sigma.data.dataset import GeoDatasetTools
from sigma.models.gine import GeoScaffoldGNN
from sigma.eval.interpretability import AttributionTools
from sigma.eval.figures import FigureTools


def _one_graph(N=16, F=4, seed=0):
    rng = np.random.default_rng(seed)
    pos = rng.standard_normal((N, 3)) * 30
    yeo = rng.integers(0, 5, size=N)
    scaffold = GeometryTools(k=4).build_scaffold(pos, yeo)
    feats = rng.standard_normal((1, N, F)).astype(np.float32)
    ds = GeoDatasetTools().build(feats, scaffold, [1], ["S0"])
    batch = next(iter(DataLoader(ds, batch_size=1)))
    return batch, scaffold, yeo, F + 3, N


# ── Atribuição ───────────────────────────────────────────────────────────────
def test_node_saliency_shape():
    batch, scaffold, yeo, in_ch, N = _one_graph()
    model = GeoScaffoldGNN(in_channels=in_ch, hidden=16, n_layers=2)
    attr = AttributionTools().node_saliency(model, batch)
    assert attr.shape == (N,)
    assert np.isfinite(attr).all() and (attr >= 0).all()


def test_yeo_attribution_mapping():
    node_attr = np.array([1.0, 3.0, 5.0, 7.0])
    yeo = np.array([0, 0, 1, 1])
    out = AttributionTools.yeo_attribution(node_attr, yeo, n_nets=2)
    assert out.tolist() == [2.0, 6.0]            # médias por rede


def test_enrichment_detects_signal():
    rng = np.random.default_rng(0)
    net_attr = rng.random(17) * 0.1
    target = [3, 7, 11]
    net_attr[target] += 1.0                       # redes-alvo claramente altas
    at = AttributionTools(n_perm=2000, seed=0)
    p_signal = at.enrichment(net_attr, target)
    p_random = at.enrichment(rng.random(17), target)
    assert p_signal < 0.05                        # enriquecimento detectado
    assert p_random > 0.1                         # sem sinal, não significativo


# ── Figuras ──────────────────────────────────────────────────────────────────
def test_figures_smoke(tmp_path):
    prof = pd.DataFrame({"site_auc": [0.9, 0.6, 0.9], "loso_dx_auc": [0.55, 0.72, 0.70]},
                        index=["AMPLITUDE", "FORMA", "FC"])
    p1 = FigureTools.profiling_plane(prof, tmp_path / "plane.png")
    p2 = FigureTools.ablation_bars({"gcn": 0.66, "gine": 0.72, "nnconv": 0.70}, tmp_path / "abl.png")
    rng = np.random.default_rng(0)
    p3 = FigureTools.glass_brain(rng.random(20), rng.standard_normal((20, 3)) * 30, tmp_path / "gb.png")
    for p in (p1, p2, p3):
        assert p.exists() and p.stat().st_size > 0
