"""Testes da FC dinâmica: janelas, e dfc_std capta NÃO-ESTACIONARIEDADE da conectividade."""
from __future__ import annotations

import numpy as np

from sigma.features.dynamic_fc import DynamicFcFeatureTools


def test_windowed_fc_shape():
    rng = np.random.default_rng(0)
    ts = rng.standard_normal((120, 6))
    dt = DynamicFcFeatureTools(win=40, step=20)
    wfc = dt.windowed_fc(ts)
    assert wfc.ndim == 3 and wfc.shape[1:] == (6, 6)
    assert wfc.shape[0] == len(dt._window_bounds(120))     # nº de janelas


def test_short_series_single_window():
    rng = np.random.default_rng(0)
    ts = rng.standard_normal((30, 5))                       # T < win
    dt = DynamicFcFeatureTools(win=40, step=20)
    assert dt.windowed_fc(ts).shape[0] == 1
    assert np.allclose(dt.dfc_std(ts), 0.0)                 # 1 janela → variabilidade 0


def test_dfc_std_detects_nonstationarity():
    """Par de ROIs correlacionado na 1ª metade e anti-correlacionado na 2ª → dFC alta nesse par;
    par estacionário → dFC baixa."""
    rng = np.random.default_rng(1)
    T, N = 160, 4
    base = rng.standard_normal((T, N))
    ts = base.copy()
    a = rng.standard_normal(T)
    ts[: T // 2, 0] = a[: T // 2]; ts[: T // 2, 1] = a[: T // 2]          # corr +
    ts[T // 2:, 0] = a[T // 2:]; ts[T // 2:, 1] = -a[T // 2:]             # corr −
    ts[:, 2] = rng.standard_normal(T); ts[:, 3] = ts[:, 2] + 0.01 * rng.standard_normal(T)  # estável

    dt = DynamicFcFeatureTools(win=40, step=20)
    wfc = dt.windowed_fc(ts)
    iu = np.triu_indices(N, 1)
    edges = {tuple(sorted((i, j))): k for k, (i, j) in enumerate(zip(*iu))}
    std = dt._vec_windows(ts).std(axis=0)
    assert std[edges[(0, 1)]] > std[edges[(2, 3)]]          # par não-estacionário varia mais


def test_extract_shapes():
    rng = np.random.default_rng(2)
    ts_list = [rng.standard_normal((100, 5)).astype(np.float32) for _ in range(4)]
    dt = DynamicFcFeatureTools(win=40, step=20)
    assert dt.extract(ts_list, "dfc_std").shape == (4, 10)
    assert dt.extract(ts_list, "dfc_mean").shape == (4, 10)
