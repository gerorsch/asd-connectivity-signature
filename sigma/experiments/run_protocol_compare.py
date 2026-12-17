"""Quadro 2×2 protocolo×modelo: roda o NOSSO logreg-FC sob o protocolo DELES (split random estratificado por
SITE, como o RethinkingBCA) vs o nosso LOSO. Isola efeito do PROTOCOLO (vazamento de site) do efeito do MODELO.

Split deles (replicado): StratifiedShuffleSplit estratificado por SITE → todo site aparece em treino E teste
(site VAZA). 10 repetições, test_size=0.2, mean±std do AUC (métrica deles = média sobre repetições).

  python -m sigma.experiments.run_protocol_compare --atlas cc200
  python -m sigma.experiments.run_protocol_compare --atlas cc400
"""
from __future__ import annotations

import argparse
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

from sigma import config
from sigma.eval.loso import loso_splits
from sigma.experiments.braingnn_data import build_connectomes
from sigma.experiments.roiseries import load_roiseries

_ROIS = {"cc200": ("rois_cc200", "_rois_cc200.1D"), "cc400": ("rois_cc400", "_rois_cc400.1D")}


def _fit_eval(X, y, tr, te, C):
    sc = StandardScaler().fit(X[tr])
    clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(sc.transform(X[tr]), y[tr])
    p = clf.predict_proba(sc.transform(X[te]))[:, 1]
    au = roc_auc_score(y[te], p) if len(set(y[te].tolist())) > 1 else np.nan
    return au, p, y[te]


def _loso(X, y, sites, C):
    allp, ally, foldauc = [], [], []
    for test_site, train_sites in loso_splits(sorted(set(sites))):
        tr = np.where(np.isin(sites, list(train_sites)))[0]; te = np.where(sites == test_site)[0]
        au, p, yt = _fit_eval(X, y, tr, te, C)
        if not np.isnan(au):
            foldauc.append(au)
        allp.extend(p.tolist()); ally.extend(yt.tolist())
    return float(np.mean(foldauc)), roc_auc_score(ally, np.array(allp))


def _random_theirs(X, y, sites, C, n_rep=10, test_size=0.2):
    """Protocolo DELES: StratifiedShuffleSplit estratificado por SITE (site vaza), n_rep repetições."""
    aucs = []
    sss = StratifiedShuffleSplit(n_splits=n_rep, test_size=test_size, random_state=0)
    for tr, te in sss.split(X, sites):          # <-- estratifica por SITE, como o RethinkingBCA
        au, _, _ = _fit_eval(X, y, tr, te, C)
        if not np.isnan(au):
            aucs.append(au)
    return float(np.mean(aucs)), float(np.std(aucs))


def main(atlas="cc200", strategy="filt_global", C=0.01):
    sub, suffix = _ROIS[atlas]
    data = load_roiseries(str(config.DATA_ROOT / "ABIDE_I" / "cpac" / strategy / sub),
                          str(config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv"),
                          suffix, fd_thresh=config.FD_THRESH)
    y, sites = data["y"], data["sites"]
    fc, _ = build_connectomes(data["ts"], tag=f"{atlas}_{strategy}")
    iu = np.triu_indices(fc.shape[1], k=1)
    X = np.nan_to_num(fc[:, iu[0], iu[1]])
    print(f"[setup] {atlas}/{strategy}: {len(y)} suj · {len(set(sites))} sites · logreg-FC C={C}\n", flush=True)

    loso_mf, loso_pool = _loso(X, y, sites, C)
    rnd_mean, rnd_std = _random_theirs(X, y, sites, C)
    print(f"{'protocolo':<28} {'AUC':>8}")
    print("-" * 38)
    print(f"{'LOSO (honesto) mean-fold':<28} {loso_mf:>8.3f}")
    print(f"{'LOSO (honesto) pooled':<28} {loso_pool:>8.3f}")
    print(f"{'random-split DELES (site vaza)':<28} {rnd_mean:>8.3f}  ±{rnd_std:.3f}", flush=True)
    print(f"\nRef Han dual-pathway (random-split, paper): 0.732 · nosso linear LOSO cc200 0.724/cc400 0.741")
    print(f"INFLAÇÃO por protocolo (random − LOSO) = {rnd_mean - loso_mf:+.3f} = vazamento de site.", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", choices=list(_ROIS), default="cc200")
    ap.add_argument("--strategy", default="filt_global")
    ap.add_argument("--C", type=float, default=0.01)
    t0 = time.time()
    main(**vars(ap.parse_args()))
    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)
