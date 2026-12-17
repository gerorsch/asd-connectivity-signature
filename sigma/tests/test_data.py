"""PR-01 — testes da camada de dados (AbideDataTools): Yeo parsing, geometria, parcelação, QC."""
from __future__ import annotations

import numpy as np
import nibabel as nib
import pytest

from sigma.data.abide import AbideDataTools
from sigma import config


@pytest.fixture(scope="module")
def tools():
    return AbideDataTools(n_rois=config.N_PARCELS, yeo_networks=config.YEO_N,
                          fd_thresh=config.FD_THRESH)


# ── parse_yeo (puro) ─────────────────────────────────────────────────────────
def test_parse_yeo_pure(tools):
    labels = ["Background",
              "17Networks_LH_VisCent_ExStr_1",
              "17Networks_LH_VisCent_ExStr_2",
              "17Networks_RH_DefaultB_PFCd_1"]
    yeo, names = tools.parse_yeo(labels)
    assert names == ["DefaultB", "VisCent"]          # ordenado, sem 'Background'
    assert yeo.tolist() == [1, 1, 0]                  # VisCent=1, DefaultB=0
    assert yeo.dtype == np.int64


def test_parse_yeo_ignores_background(tools):
    labels = ["Background", "17Networks_LH_VisCent_ExStr_1"]
    yeo, names = tools.parse_yeo(labels)
    assert len(yeo) == 1                               # Background não vira parcel


# ── geometria real (atlas Schaefer cacheado) ─────────────────────────────────
@pytest.mark.slow
def test_build_geometry_real(tools):
    geo = tools.build_geometry()
    assert geo.pos.shape == (config.N_PARCELS, 3)      # centroides MNI
    assert geo.yeo.shape == (config.N_PARCELS,)
    assert len(geo.net_names) == config.YEO_N          # 17 redes Yeo
    assert set(geo.yeo.tolist()) == set(range(config.YEO_N))
    assert not np.isnan(geo.pos).any()
    # centroides em mm plausíveis (cérebro cabe em ~|120| mm)
    assert np.abs(geo.pos).max() < 120


# ── parcelação (NIfTI sintético pequeno) ─────────────────────────────────────
def test_parcellate_synthetic(tools):
    rng = np.random.default_rng(0)
    labels = np.zeros((4, 4, 4), dtype=np.int16)
    labels[:2] = 1
    labels[2:] = 2                                      # 2 parcels
    labels_img = nib.Nifti1Image(labels, np.eye(4))
    func = rng.random((4, 4, 4, 6)).astype(np.float32)
    func_img = nib.Nifti1Image(func, np.eye(4))

    ts = tools.parcellate(func_img, labels_img=labels_img)
    assert ts.shape == (6, 2)                           # (T, n_parcels)
    expected_p1 = func[labels == 1].mean(axis=0)        # média dos voxels do parcel 1
    np.testing.assert_allclose(ts[:, 0], expected_p1, rtol=1e-4, atol=1e-4)


# ── QC ───────────────────────────────────────────────────────────────────────
def test_qc_mask(tools):
    mask = tools.qc_mask([0.1, 0.2, 0.19, 0.5, 0.0])
    assert mask.tolist() == [True, False, True, False, True]  # >=0.2 reprovado
