"""XGBoost na FC vetorizada sob LOSO — baseline NÃO-LINEAR (motivado por Sadeghi et al. 2024, que usa GBDT em
séries fMRI). Testa se um modelo tabular não-linear acha interações entre arestas que o logreg linear (0.72) perde.

Também roda XGBoost nas features intra-ROI de amplitude (ALFF/var/mean) como controle da estratégia "features
por-nó via XGBoost" (esperado fraco: GATE 1 já mostrou intra-ROI ≈ 0.58-0.62 p/ ASD).

  python -m sigma.experiments.run_xgb_fc --atlas cc200
"""
from __future__ import annotations

import argparse
import time

import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score
from xgboost import XGBClassifier

from sigma import config
from sigma.eval.loso import loso_splits
from sigma.experiments.braingnn_data import build_connectomes
from sigma.experiments.roiseries import load_roiseries

_ROIS = {"cc200": ("rois_cc200", "_rois_cc200.1D"), "cc400": ("rois_cc400", "_rois_cc400.1D")}


def _loso_xgb(X, y, sites, splits, seeds, **xgb):
    per_seed = []
    for seed in seeds:
        allp, ally, foldauc = [], [], []
        for test_site, train_sites in splits:
            tr = np.where(np.isin(sites, list(train_sites)))[0]
            te = np.where(sites == test_site)[0]
            spw = float((y[tr] == 0).sum()) / max(1, (y[tr] == 1).sum())   # balancear classes
            clf = XGBClassifier(random_state=seed, scale_pos_weight=spw, n_jobs=8,
                                eval_metric="logloss", **xgb)
            clf.fit(X[tr], y[tr])
            p = clf.predict_proba(X[te])[:, 1]
            allp.extend(p.tolist()); ally.extend(y[te].tolist())
            if len(set(y[te].tolist())) > 1:
                foldauc.append(roc_auc_score(y[te], p))
        allp, ally = np.array(allp), np.array(ally)
        per_seed.append((roc_auc_score(ally, allp), float(np.mean(foldauc)),
                         accuracy_score(ally, (allp >= 0.5).astype(int))))
    a = np.array(per_seed)
    return a[:, 0].mean(), a[:, 0].std(), a[:, 1].mean(), a[:, 2].mean()


def _amplitude_features(ts_list):
    """Features intra-ROI de amplitude/escala (var, média-abs, ALFF-proxy) — controle 'features por-nó'."""
    feats = []
    for ts in ts_list:                                    # ts (T, N)
        v = ts.var(0); m = np.abs(ts).mean(0)
        alff = np.sqrt((np.abs(np.fft.rfft(ts - ts.mean(0), axis=0)) ** 2).mean(0))
        feats.append(np.concatenate([v, m, alff]))
    return np.nan_to_num(np.stack(feats).astype(np.float32))


def main(atlas="cc200", strategy="filt_global", seeds=None, n_estimators=300, max_depth=4, lr=0.05):
    seeds = seeds or config.SEEDS
    sub, suffix = _ROIS[atlas]
    data = load_roiseries(str(config.DATA_ROOT / "ABIDE_I" / "cpac" / strategy / sub),
                          str(config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv"),
                          suffix, fd_thresh=config.FD_THRESH)
    y, sites = data["y"], data["sites"]
    fc, _ = build_connectomes(data["ts"], tag=f"{atlas}_{strategy}")
    iu = np.triu_indices(fc.shape[1], k=1)
    FC = np.nan_to_num(fc[:, iu[0], iu[1]])
    splits = loso_splits(sorted(set(sites)))
    xgb = dict(n_estimators=n_estimators, max_depth=max_depth, learning_rate=lr,
               subsample=0.8, colsample_bytree=0.3, reg_lambda=1.0)
    print(f"[setup] {atlas}: {len(y)} suj · FC-dim={FC.shape[1]} · XGB(n={n_estimators},d={max_depth},lr={lr}) · "
          f"{len(seeds)} seeds\n", flush=True)
    print(f"{'features':<18} {'pooled':>8} {'±':>6} {'mean-fold':>10} {'acc':>7}   (linear logreg: 0.724/0.709)")
    print("-" * 60)
    pl, sd, mf, ac = _loso_xgb(FC, y, sites, splits, seeds, **xgb)
    print(f"{'XGBoost FC':<18} {pl:>8.3f} {sd:>6.3f} {mf:>10.3f} {ac:>7.3f}", flush=True)
    AMP = _amplitude_features(data["ts"])
    pl2, sd2, mf2, ac2 = _loso_xgb(AMP, y, sites, splits, seeds, **xgb)
    print(f"{'XGBoost intra-ROI':<18} {pl2:>8.3f} {sd2:>6.3f} {mf2:>10.3f} {ac2:>7.3f}", flush=True)
    print(f"\nCRITÉRIO: XGBoost FC > 0.724 = ganho NÃO-LINEAR real (positivo); ≤ 0.724 = sinal da FC é linear.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", choices=list(_ROIS), default="cc200")
    ap.add_argument("--strategy", default="filt_global")
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--n-estimators", dest="n_estimators", type=int, default=300)
    ap.add_argument("--max-depth", dest="max_depth", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.05)
    t0 = time.time()
    main(**vars(ap.parse_args()))
    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)
