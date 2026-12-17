"""PR-08 — testes do treino LOSO: leakage-free do scaler, smoke que popula o store."""
from __future__ import annotations

import numpy as np
import pytest

from sigma.data.geometry import GeometryTools
from sigma.experiments.train import TrainTools

# reuso do store do MOSAIC
from sigma._reuse import ensure_reuse_on_path
ensure_reuse_on_path()
from tools.store import PredictionStore  # noqa: E402


def _synth(S=24, N=16, F=4, n_sites=3, seed=0):
    rng = np.random.default_rng(seed)
    pos = rng.standard_normal((N, 3)) * 30.0
    yeo = rng.integers(0, 3, size=N)
    scaffold = GeometryTools(k=4).build_scaffold(pos, yeo)
    feats = rng.standard_normal((S, N, F)).astype(np.float32)
    y = rng.integers(0, 2, size=S)
    sites = np.array([f"S{ i % n_sites }" for i in range(S)])
    return feats, scaffold, y, sites


# ── leakage-free do scaler ───────────────────────────────────────────────────
def test_standardize_fit_on_train_only():
    feats, *_ = _synth()
    train_idx = np.arange(12)
    z = TrainTools.standardize(feats, train_idx)
    F = feats.shape[2]
    tr = feats[train_idx].reshape(-1, F)
    mu, sd = tr.mean(0), tr.std(0) + 1e-8
    # transform de QUALQUER amostra usa estatísticas do treino (inclui teste, sem usar labels)
    expected = (feats[20] - mu) / sd
    np.testing.assert_allclose(z[20], expected, rtol=1e-5)
    # média ~0 nas colunas, medida sobre o treino (prova ajuste no treino)
    np.testing.assert_allclose(z[train_idx].reshape(-1, F).mean(0), np.zeros(F), atol=1e-5)


# ── smoke LOSO popula o store ────────────────────────────────────────────────
def test_loso_smoke_populates_store(tmp_path):
    feats, scaffold, y, sites = _synth()
    store = PredictionStore(tmp_path / "preds.csv")
    tt = TrainTools(epochs=2, batch_size=8, patience=2, device="cpu")
    aucs = tt.run_loso(feats, scaffold, y, sites, seed=42, store=store, model_tag="geoscaffold")

    df = store.load()
    assert len(aucs) == 3                                   # uma fold por site
    assert set(df["site"]) == {"S0", "S1", "S2"}            # todos os sites como teste
    assert set(df["model"]) == {"geoscaffold"}
    assert len(df) == len(feats)                            # um logit por sujeito (held-out)
    # nenhum sujeito previsto fora do seu site (file_id = "<site>_<idx>")
    assert all(fid.startswith(site) for fid, site in zip(df["file_id"], df["site"]))


def test_no_site_leakage_in_fold(tmp_path):
    feats, scaffold, y, sites = _synth()
    store = PredictionStore(tmp_path / "p.csv")
    tt = TrainTools(epochs=1, batch_size=8, patience=1, device="cpu")
    # site de teste não pode estar nos train_sites
    with pytest.raises(AssertionError):
        tt.run_fold(feats, scaffold, y, sites, train_sites=["S0", "S1"], test_site="S1",
                    seed=0, store=store)
