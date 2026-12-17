"""Smoke do pipeline de extração + GATE (sem download): famílias a partir de ts sintético."""
from __future__ import annotations

import numpy as np

from sigma.experiments.extract import FeatureExtractionTools
from sigma.eval.profiling import ProfileTools, gate1_decision


def test_extract_families_shapes(tmp_path):
    rng = np.random.default_rng(0)
    N = 8
    ts_list = [rng.standard_normal((rng.integers(64, 96), N)).astype(np.float32)
               for _ in range(6)]                       # T variável por sujeito
    ext = FeatureExtractionTools(data_dir=str(tmp_path / "d"),
                                 cache_dir=str(tmp_path / "c"), n_jobs=1)
    fams = ext.extract_families(ts_list, tag="smoke")
    S = len(ts_list)
    assert fams["FORMA"].shape[0] == S and fams["FORMA"].shape[1] == N
    assert fams["AMPLITUDE"].shape == (S, N, 3)
    assert fams["FC"].shape == (S, N * (N - 1) // 2)
    assert np.isfinite(fams["FORMA"]).all()


def test_extract_caches(tmp_path):
    rng = np.random.default_rng(1)
    ts_list = [rng.standard_normal((64, 6)).astype(np.float32) for _ in range(4)]
    ext = FeatureExtractionTools(data_dir=str(tmp_path / "d"),
                                 cache_dir=str(tmp_path / "c"), n_jobs=1)
    a = ext.extract_families(ts_list, tag="t")
    assert (tmp_path / "c" / "feats_t.npz").exists()     # cacheou
    b = ext.extract_families(ts_list, tag="t")           # lê do cache
    np.testing.assert_array_equal(a["FORMA"], b["FORMA"])


def test_profiling_on_extracted(tmp_path):
    """Famílias extraídas alimentam ProfileTools + GATE sem erro."""
    rng = np.random.default_rng(2)
    ts_list = [rng.standard_normal((64, 6)).astype(np.float32) for _ in range(18)]
    ext = FeatureExtractionTools(data_dir=str(tmp_path / "d"),
                                 cache_dir=str(tmp_path / "c"), n_jobs=1)
    fams = ext.extract_families(ts_list, tag="p")
    y = rng.integers(0, 2, size=18)
    sites = np.array([f"S{i % 3}" for i in range(18)])
    prof = ProfileTools(n_splits=3).profile(
        {"AMPLITUDE": fams["AMPLITUDE"], "FORMA": fams["FORMA"], "FC": fams["FC"]}, y, sites)
    assert list(prof.index) == ["AMPLITUDE", "FORMA", "FC"]
    gate1_decision(prof, fc_name="FC")                   # não levanta
