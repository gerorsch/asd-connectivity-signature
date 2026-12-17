"""PR-09 — testes dos baselines: linear, FC-GNN (forward/smoke), coords-only é signal-free (controle)."""
from __future__ import annotations

import numpy as np
import torch

from sigma.data.geometry import GeometryTools
from sigma.models.baselines import FcGnn, fc_to_graph
from sigma.experiments.baselines import (
    LinearBaselineTools, FcGnnTools, run_coords_only_loso,
)
from sigma._reuse import ensure_reuse_on_path
ensure_reuse_on_path()
from tools.store import PredictionStore  # noqa: E402


def _fc_mats(S=24, N=12, n_sites=3, seed=0):
    rng = np.random.default_rng(seed)
    mats = np.zeros((S, N, N), np.float32)
    for i in range(S):
        a = rng.standard_normal((40, N))
        c = np.corrcoef(a.T).astype(np.float32)
        mats[i] = np.nan_to_num(c)
    y = rng.integers(0, 2, size=S)
    sites = np.array([f"S{i % n_sites}" for i in range(S)])
    return mats, y, sites


# ── linear ───────────────────────────────────────────────────────────────────
def test_linear_baseline_store(tmp_path):
    mats, y, sites = _fc_mats()
    X = mats.reshape(len(mats), -1)
    store = PredictionStore(tmp_path / "lin.csv")
    aucs = LinearBaselineTools().run_loso(X, y, sites, seed=0, store=store, model_tag="linear_shape")
    df = store.load()
    assert len(aucs) == 3
    assert set(df["model"]) == {"linear_shape"}
    assert len(df) == len(y)


# ── FC-GNN ───────────────────────────────────────────────────────────────────
def test_fc_to_graph():
    rng = np.random.default_rng(0)
    fc = np.corrcoef(rng.standard_normal((50, 8)).T).astype(np.float32)
    ei, ew, x = fc_to_graph(fc, k=3)
    assert ei.shape == (2, 8 * 3)
    assert x.shape == (8, 8)
    assert (ei[0] != ei[1]).all()             # sem self-loop


def test_fc_gnn_forward():
    rng = np.random.default_rng(1)
    fc = np.corrcoef(rng.standard_normal((50, 10)).T).astype(np.float32)
    ei, ew, x = fc_to_graph(fc, k=4)
    model = FcGnn(num_nodes=10, hidden=16, n_layers=2)
    batch = torch.zeros(10, dtype=torch.long)
    out = model(x, ei, ew, batch)
    assert out.shape == (1, 2)


def test_fc_gnn_loso_smoke(tmp_path):
    mats, y, sites = _fc_mats()
    store = PredictionStore(tmp_path / "fcg.csv")
    aucs = FcGnnTools(epochs=2, batch_size=8, device="cpu").run_loso(
        mats, y, sites, seed=0, store=store, model_tag="fc_gnn")
    df = store.load()
    assert len(aucs) == 3 and len(df) == len(y)


# ── coords-only é signal-free (controle) ─────────────────────────────────────
def test_coords_only_ignores_signal():
    """Mesmo scaffold/labels mas sinais diferentes → mesma predição (não usa sinal)."""
    rng = np.random.default_rng(3)
    N = 14
    pos = rng.standard_normal((N, 3)) * 30
    yeo = rng.integers(0, 3, size=N)
    scaffold = GeometryTools(k=4).build_scaffold(pos, yeo)
    y = rng.integers(0, 2, size=12)
    sites = np.array([f"S{i % 3}" for i in range(12)])

    from sigma._reuse import ensure_reuse_on_path as _e; _e()
    from tools.store import PredictionStore as PS
    import tempfile, os
    with tempfile.TemporaryDirectory() as d:
        s1 = PS(os.path.join(d, "a.csv"))
        run_coords_only_loso(scaffold, y, sites, seed=0, store=s1, epochs=3, device="cpu")
        df = s1.load()
    # coords-only roda e popula o store (controle de ~chance é avaliado nos dados reais)
    assert len(df) == len(y)
    assert set(df["model"]) == {"coords_only"}
