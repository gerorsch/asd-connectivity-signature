"""Tangent-space FC + logreg LOSO (Dadi et al. 2019) — a melhor REPRESENTAÇÃO de FC, sob LOSO honesto.

Tangent LOG-EUCLIDIANO (rápido): por sujeito, S_i = logm(covariância) UMA vez (cacheado). As features são
o triângulo superior de S_i; o StandardScaler por fold centra (absorve o whitening pela referência de
treino → leakage-free, aproxima o tangent Riemanniano). Compara Pearson vs tangent log-euclidiano.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from sigma import config
from sigma.eval.loso import loso_splits
from sigma.experiments.roiseries import load_roiseries

_ROIS = {"cc200": ("rois_cc200", "_rois_cc200.1D"), "cc400": ("rois_cc400", "_rois_cc400.1D")}


def _logm_cov(ts, eps=1e-4):
    """logm da covariância regularizada (via eigh, simétrica PSD). ts (T,R) → (R,R)."""
    c = np.cov(ts.T)
    c = c + eps * np.trace(c) / c.shape[0] * np.eye(c.shape[0])   # regulariza (shrink p/ PD)
    w, V = eigh(c)
    w = np.clip(w, 1e-8, None)
    return (V * np.log(w)) @ V.T


def _features(ts_list, kind, tag):
    """Pearson (corr upper-tri) ou tangent (logm-cov upper-tri), cacheado."""
    R = ts_list[0].shape[1]; iu = np.triu_indices(R, k=1 if kind == "correlation" else 0)
    cache = config.OUTPUTS / "cache" / f"featrep_{kind}_{tag}.npy"
    cache.parent.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        return np.load(cache)
    feats = []
    for ts in ts_list:
        M = np.nan_to_num(np.corrcoef(ts.T)) if kind == "correlation" else _logm_cov(ts)
        feats.append(M[iu])
    X = np.stack(feats).astype(np.float32)
    np.save(cache, X)
    return X


def _loso_X(X, y, sites, C=0.01):
    fold_auc, allp, ally = [], [], []
    for test_site, train_sites in loso_splits(sorted(set(sites))):
        tr = np.where(np.isin(sites, train_sites))[0]; te = np.where(sites == test_site)[0]
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(C=C, max_iter=2000).fit(sc.transform(X[tr]), y[tr])
        p = clf.predict_proba(sc.transform(X[te]))[:, 1]
        fold_auc.append(roc_auc_score(y[te], p) if len(set(y[te])) > 1 else np.nan)
        allp.extend(p); ally.extend(y[te])
    allp, ally = np.array(allp), np.array(ally)
    return dict(mean_fold=float(np.nanmean(fold_auc)), pooled=float(roc_auc_score(ally, allp)),
                acc=float(accuracy_score(ally, (allp >= 0.5).astype(int))))


def run(atlas="cc200", strategy="filt_global"):
    sub, suffix = _ROIS[atlas]
    data = load_roiseries(str(config.DATA_ROOT / "ABIDE_I" / "cpac" / strategy / sub),
                          str(config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv"),
                          suffix, fd_thresh=config.FD_THRESH)
    y, sites, ts = data["y"], data["sites"], data["ts"]
    tag = f"{atlas}_{strategy}"
    print(f"[setup] {atlas}: {len(y)} sujeitos · {ts[0].shape[1]} ROIs · {len(set(sites))} sites", flush=True)
    out = {}
    for kind in ("correlation", "tangent"):
        t0 = time.time()
        X = _features(ts, kind, tag)
        r = _loso_X(X, y, sites)
        out[kind] = r
        print(f"  {kind:<12} mean-fold={r['mean_fold']:.3f} pooled={r['pooled']:.3f} acc={r['acc']:.3f}  "
              f"({time.time()-t0:.0f}s)", flush=True)
    (config.OUTPUTS / f"tangent_{atlas}_{strategy}.json").write_text(json.dumps(out, indent=2))
    d = out["tangent"]["pooled"] - out["correlation"]["pooled"]
    print(f"[{atlas}] tangent − Pearson (pooled) = {d:+.3f}", flush=True)
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", choices=list(_ROIS), default="cc200")
    ap.add_argument("--strategy", default="filt_global")
    run(**vars(ap.parse_args()))
