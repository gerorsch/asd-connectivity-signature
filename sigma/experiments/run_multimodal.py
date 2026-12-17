"""Fusão MULTIMODAL FC + sMRI sob LOSO — a estrutura (sMRI) adiciona sinal sobre a funcional (FC)?

sMRI = 317 features FreeSurfer (volumes subcorticais + córtex Desikan: área/vol/espessura/curvatura, vol
normalizado por eTIV). Só sujeitos com FreeSurfer (have=True). Leakage-free: imputação (mediana treino) +
StandardScaler ajustados no treino. Testa logreg E XGBoost em [FC], [sMRI], [FC+sMRI].

  python -m sigma.experiments.run_multimodal --atlas cc200
"""
from __future__ import annotations

import argparse
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from sigma import config
from sigma.eval.loso import loso_splits
from sigma.experiments.braingnn_data import build_connectomes
from sigma.experiments.roiseries import load_roiseries

_ROIS = {"cc200": ("rois_cc200", "_rois_cc200.1D"), "cc400": ("rois_cc400", "_rois_cc400.1D")}
_XGB = dict(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.3,
            reg_lambda=1.0, tree_method="hist", eval_metric="logloss")


def _prep(Xtr, Xte):
    """Imputa NaN c/ mediana do TREINO + StandardScaler (treino). Leakage-free."""
    med = np.nanmedian(Xtr, axis=0); med = np.nan_to_num(med)
    Xtr = np.where(np.isnan(Xtr), med, Xtr); Xte = np.where(np.isnan(Xte), med, Xte)
    sc = StandardScaler().fit(Xtr)
    return sc.transform(Xtr), sc.transform(Xte)


def _loso(mats, y, sites, splits, seeds, clf):
    """mats = matriz de features (já concatenada). Retorna pooled AUC (média±std sobre seeds)."""
    aucs = []
    for seed in seeds:
        allp, ally = [], []
        for test_site, train_sites in splits:
            tr = np.where(np.isin(sites, list(train_sites)))[0]
            te = np.where(sites == test_site)[0]
            Xtr, Xte = _prep(mats[tr], mats[te])
            if clf == "logreg":
                m = LogisticRegression(C=0.01, max_iter=2000, class_weight="balanced").fit(Xtr, y[tr])
            else:
                spw = float((y[tr] == 0).sum()) / max(1, (y[tr] == 1).sum())
                m = XGBClassifier(random_state=seed, scale_pos_weight=spw, n_jobs=8, **_XGB).fit(Xtr, y[tr])
            allp.extend(m.predict_proba(Xte)[:, 1].tolist()); ally.extend(y[te].tolist())
        aucs.append(roc_auc_score(ally, allp))
    return float(np.mean(aucs)), float(np.std(aucs))


def main(atlas="cc200", strategy="filt_global", seeds=None, do_xgb=True):
    seeds = seeds or [42]
    sub, suffix = _ROIS[atlas]
    data = load_roiseries(str(config.DATA_ROOT / "ABIDE_I" / "cpac" / strategy / sub),
                          str(config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv"),
                          suffix, fd_thresh=config.FD_THRESH)
    y, sites = data["y"], data["sites"]
    fc, _ = build_connectomes(data["ts"], tag=f"{atlas}_{strategy}")
    iu = np.triu_indices(fc.shape[1], k=1)
    FC = np.nan_to_num(fc[:, iu[0], iu[1]])
    sm = np.load(config.OUTPUTS / "cache" / f"smri_{atlas}_{strategy}.npz", allow_pickle=True)
    SMRI, have = sm["X"], sm["have"]
    keep = np.where(have)[0]                                  # só sujeitos com FreeSurfer
    FC, SMRI, y, sites = FC[keep], SMRI[keep], y[keep], sites[keep]
    splits = loso_splits(sorted(set(sites.tolist())))
    print(f"[setup] {atlas}: {len(y)} suj c/ sMRI · FC={FC.shape[1]} · sMRI={SMRI.shape[1]} · seeds={seeds}\n",
          flush=True)

    mods = {"FC": FC, "sMRI": SMRI, "FC+sMRI": np.hstack([FC, SMRI])}
    clfs = ["logreg"] + (["xgb"] if do_xgb else [])
    print(f"{'modalidade':<10} {'logreg':>16} {'xgb':>16}")
    print("-" * 44)
    rows = {}
    for name, X in mods.items():
        cells = []
        for clf in clfs:
            a, s = _loso(X, y, sites, splits, seeds, clf)
            cells.append(f"{a:.3f}±{s:.3f}"); rows[(name, clf)] = a
        print(f"{name:<10} " + " ".join(f"{c:>16}" for c in cells), flush=True)
    base = rows.get(("FC", "logreg"))
    print(f"\nBaseline FC-só (logreg) = {base:.3f} (ref linear cc200 0.724). "
          f"CRITÉRIO: FC+sMRI > FC → estrutura ADICIONA sobre a funcional.")
    for clf in clfs:
        d = rows[("FC+sMRI", clf)] - rows[("FC", clf)]
        print(f"  {clf}: FC+sMRI − FC = {d:+.3f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", choices=list(_ROIS), default="cc200")
    ap.add_argument("--strategy", default="filt_global")
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--no-xgb", dest="do_xgb", action="store_false")
    t0 = time.time()
    main(**vars(ap.parse_args()))
    print(f"\n[done] {time.time()-t0:.0f}s", flush=True)
