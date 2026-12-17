"""Teste do loader de séries ROI (.1D) + fenótipo + QC."""
from __future__ import annotations

import numpy as np
import pandas as pd

from sigma.experiments.roiseries import load_roiseries


def test_load_roiseries_qc_and_labels(tmp_path):
    rng = np.random.default_rng(0)
    suffix = "_rois_cc400.1D"
    # 3 sujeitos .1D
    for fid in ["A_001", "B_002", "C_003"]:
        np.savetxt(tmp_path / f"{fid}{suffix}", rng.standard_normal((60, 5)))
    # fenótipo: C_003 reprovado no FD; B_002 é controle (DX=2)
    pheno = pd.DataFrame({
        "FILE_ID": ["A_001", "B_002", "C_003", "Z_999"],
        "DX_GROUP": [1, 2, 1, 1],
        "SITE_ID": ["S1", "S2", "S1", "S9"],
        "func_mean_fd": [0.10, 0.15, 0.50, 0.05],   # C_003 >= 0.2 → fora
    })
    csv = tmp_path / "pheno.csv"
    pheno.to_csv(csv, index=False)

    data = load_roiseries(str(tmp_path), str(csv), suffix, fd_thresh=0.2)
    assert len(data["ts"]) == 2                      # A e B passam; C reprovado; Z_999 sem .1D
    assert set(data["fids"]) == {"A_001", "B_002"}
    # y: A_001 ASD=1, B_002 TD=0
    m = dict(zip(data["fids"], data["y"]))
    assert m["A_001"] == 1 and m["B_002"] == 0
    assert data["ts"][0].shape[1] == 5               # (T, N_rois)
