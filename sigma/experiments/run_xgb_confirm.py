"""Confirmação do positivo XGBoost-FC: multi-seed + DeLong PAREADO (XGBoost vs logreg nos MESMOS sujeitos).

O 1-seed deu XGBoost-FC 0.741 > logreg 0.724 (+0.017). Aqui: 5 seeds (média±std) e, no seed0, salva as predições
pooled pareadas (label, p_logreg, p_xgb) → DeLong. CRITÉRIO: o ganho sobrevive ao ruído E é significativo?

  python -m sigma.experiments.run_xgb_confirm --atlas cc200
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from sigma import config
from sigma.eval.loso import loso_splits
from sigma.experiments.braingnn_data import build_connectomes
from sigma.experiments.roiseries import load_roiseries

from tools.stats import delong_roc_test

_ROIS = {"cc200": ("rois_cc200", "_rois_cc200.1D"), "cc400": ("rois_cc400", "_rois_cc400.1D")}


def _fold_preds(X, y, sites, splits, seed):
    """Pooled preds de XGBoost e logreg (MESMOS folds/sujeitos) sob LOSO."""
    xp, lp, yy = [], [], []
    for test_site, train_sites in splits:
        tr = np.where(np.isin(sites, list(train_sites)))[0]
        te = np.where(sites == test_site)[0]
        spw = float((y[tr] == 0).sum()) / max(1, (y[tr] == 1).sum())
        xgb = XGBClassifier(random_state=seed, scale_pos_weight=spw, n_jobs=8, eval_metric="logloss",
                            n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                            colsample_bytree=0.3, reg_lambda=1.0).fit(X[tr], y[tr])
        sc = StandardScaler().fit(X[tr])
        lg = LogisticRegression(C=0.01, max_iter=2000, class_weight="balanced").fit(sc.transform(X[tr]), y[tr])
        xp.extend(xgb.predict_proba(X[te])[:, 1].tolist())
        lp.extend(lg.predict_proba(sc.transform(X[te]))[:, 1].tolist())
        yy.extend(y[te].tolist())
    return np.array(xp), np.array(lp), np.array(yy)


def main(atlas="cc200", strategy="filt_global", seeds=None):
    seeds = seeds or config.SEEDS
    sub, suffix = _ROIS[atlas]
    data = load_roiseries(str(config.DATA_ROOT / "ABIDE_I" / "cpac" / strategy / sub),
                          str(config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv"),
                          suffix, fd_thresh=config.FD_THRESH)
    y, sites = data["y"], data["sites"]
    fc, _ = build_connectomes(data["ts"], tag=f"{atlas}_{strategy}")
    iu = np.triu_indices(fc.shape[1], k=1)
    X = np.nan_to_num(fc[:, iu[0], iu[1]])
    splits = loso_splits(sorted(set(sites)))
    print(f"[setup] {atlas}: {len(y)} suj · FC-dim={X.shape[1]} · {len(seeds)} seeds\n", flush=True)

    xg_auc, lg_auc = [], []
    for i, seed in enumerate(seeds):
        xp, lp, yy = _fold_preds(X, y, sites, splits, seed)
        xg_auc.append(roc_auc_score(yy, xp)); lg_auc.append(roc_auc_score(yy, lp))
        print(f"  seed={seed}  XGB={xg_auc[-1]:.3f}  logreg={lg_auc[-1]:.3f}  Δ={xg_auc[-1]-lg_auc[-1]:+.3f}",
              flush=True)
        if i == 0:
            pd.DataFrame({"label": yy, "p_logreg": lp, "p_xgb": xp}).to_csv(
                config.OUTPUTS / f"xgb_vs_logreg_preds_{atlas}_{strategy}.csv", index=False)
            _, _, z, p = delong_roc_test(yy, lp, xp)
            print(f"  [seed0 DeLong pareado XGB vs logreg] z={z:.2f}, p={p:.3f}  → "
                  f"{'SIG' if p < 0.05 else 'NÃO-sig'}", flush=True)
    xg, lg = np.array(xg_auc), np.array(lg_auc)
    print(f"\n=== XGBoost vs logreg na FC · {atlas} LOSO (pooled AUC) ===")
    print(f"  XGBoost : {xg.mean():.3f} ± {xg.std():.3f}")
    print(f"  logreg  : {lg.mean():.3f} ± {lg.std():.3f}")
    print(f"  Δ médio : {(xg-lg).mean():+.3f}  → {'XGBoost ganha' if (xg-lg).mean()>0 else 'sem ganho'} "
          f"(paired-seed std {(xg-lg).std():.3f})", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", choices=list(_ROIS), default="cc200")
    ap.add_argument("--strategy", default="filt_global")
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    t0 = time.time()
    main(**vars(ap.parse_args()))
    print(f"\n[done] {time.time()-t0:.0f}s", flush=True)
