"""Extração tsfresh por-ROI (metodologia Sadeghi et al. 2024) — features temporais ricas como node features.

Por sujeito: série BOLD z-scorizada por ROI, truncada a L (evita confound de comprimento×site), → tsfresh
EfficientFCParameters (777 features/ROI) → 200×777 = 155.400 features/exame. Cacheado em outputs/cache.
Seleção de features é LEAKAGE-FREE (feita por-fold no treino, no runner) — aqui só extrai + imputa.

  python -m sigma.experiments.tsfresh_extract --atlas cc200 --L 116
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from tsfresh import extract_features
from tsfresh.feature_extraction import EfficientFCParameters
from tsfresh.utilities.dataframe_functions import impute

from sigma import config
from sigma.experiments.roiseries import load_roiseries

_ROIS = {"cc200": ("rois_cc200", "_rois_cc200.1D"), "cc400": ("rois_cc400", "_rois_cc400.1D")}
_PARAMS = EfficientFCParameters()


def _one(ts, L):
    """ts (T,N) → vetor de features (N*F,). z-score por ROI + trunca a L."""
    z = (ts - ts.mean(0)) / (ts.std(0) + 1e-8)
    z = z[:L]                                            # trunca (comprimento uniforme onde possível)
    T, N = z.shape
    df = pd.DataFrame({"id": np.repeat(np.arange(N), T), "time": np.tile(np.arange(T), N),
                       "value": z.T.reshape(-1)})
    f = extract_features(df, column_id="id", column_sort="time", default_fc_parameters=_PARAMS,
                         n_jobs=0, disable_progressbar=True)
    f = f.sort_index()                                   # ROIs em ordem 0..N-1
    return f.values.reshape(-1).astype(np.float32), list(f.columns)


def main(atlas="cc200", strategy="filt_global", L=116, n_jobs=8):
    sub, suffix = _ROIS[atlas]
    data = load_roiseries(str(config.DATA_ROOT / "ABIDE_I" / "cpac" / strategy / sub),
                          str(config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv"),
                          suffix, fd_thresh=config.FD_THRESH)
    ts_list, y, sites = data["ts"], data["y"], data["sites"]
    print(f"[extract] {atlas}: {len(y)} suj · L={L} · tsfresh EfficientFC ({len(_PARAMS)} calc/ROI) · n_jobs={n_jobs}",
          flush=True)
    t0 = time.time()
    out = Parallel(n_jobs=n_jobs, verbose=5)(delayed(_one)(ts, L) for ts in ts_list)
    X = np.stack([o[0] for o in out])
    names = out[0][1]
    N = ts_list[0].shape[1]
    feat_names = [f"roi{r}__{c}" for r in range(N) for c in names]   # F por ROI, blocos por ROI
    X = impute(pd.DataFrame(X)).values.astype(np.float32)             # NaN/inf → mediana/0 (por coluna)
    cache = config.OUTPUTS / "cache" / f"tsfresh_{atlas}_{strategy}_L{L}.npz"
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, X=X, y=y, sites=sites, feat_names=np.array(feat_names))
    print(f"[extract] X{X.shape} salvo em {cache.name} · {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", choices=list(_ROIS), default="cc200")
    ap.add_argument("--strategy", default="filt_global")
    ap.add_argument("--L", type=int, default=116)
    ap.add_argument("--n-jobs", dest="n_jobs", type=int, default=8)
    main(**vars(ap.parse_args()))
