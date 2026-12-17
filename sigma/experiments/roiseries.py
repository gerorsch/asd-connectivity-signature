"""Loader de séries ROI já parceladas (.1D do PCP) + fenótipo — para rodar o GATE 1 SEM baixar
func_preproc. As features intra-ROI/FC funcionam sobre qualquer parcelação, então o go/no-go pode
usar o cc200/cc400 já em disco.
"""
from __future__ import annotations

from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd


def load_roiseries(rois_dir: str, pheno_csv: str, suffix: str,
                   fd_thresh: float = 0.2) -> dict:
    """Carrega (ts_list, y, sites, fd, fids) das .1D + CSV fenotípico, com QC de FD.

    y = (DX_GROUP == 1) → ASD=1. sites = SITE_ID. Descarta func_mean_fd >= fd_thresh.
    """
    pheno = pd.read_csv(pheno_csv).set_index("FILE_ID")
    ts, y, sites, fd, fids, age, sex, eye = [], [], [], [], [], [], [], []
    for f in sorted(glob(str(Path(rois_dir) / f"*{suffix}"))):
        fid = Path(f).name[: -len(suffix)]
        if fid not in pheno.index:
            continue
        row = pheno.loc[fid]
        mean_fd = float(row["func_mean_fd"])
        if not (mean_fd < fd_thresh):
            continue
        arr = np.loadtxt(f)
        if arr.ndim != 2 or arr.shape[0] < 16:
            continue
        ts.append(arr.astype(np.float32))               # (T, N)
        y.append(int(int(row["DX_GROUP"]) == 1))
        sites.append(str(row["SITE_ID"]))
        fd.append(mean_fd)
        fids.append(fid)
        age.append(float(row["AGE_AT_SCAN"]))           # demografia p/ grafo populacional
        sex.append(int(row["SEX"]))
        # eye-status (1=aberto, 2=fechado; nuisance de AQUISIÇÃO p/ adversarial). NaN→0=desconhecido.
        es = row["EYE_STATUS_AT_SCAN"] if "EYE_STATUS_AT_SCAN" in pheno.columns else np.nan
        eye.append(int(es) if pd.notna(es) else 0)
    return dict(ts=ts, y=np.array(y), sites=np.array(sites), fd=np.array(fd), fids=fids,
                age=np.array(age), sex=np.array(sex), eye=np.array(eye))
