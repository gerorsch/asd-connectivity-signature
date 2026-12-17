"""Bússola p/ dado novo: classificação ASD-vs-TD DENTRO de um único site (sem confound de site por construção).

Diferente do LOSO (cross-site) e do random-misturado: treina E testa no MESMO site (um scanner, um protocolo).
Se within-site ≫ teto LOSO (0.72) → o teto é HETEROGENEIDADE de site (→ coorte harmonizada/single-protocol ajuda).
Se within-site ≈ 0.72 → o teto é SINAL FRACO da FC (→ precisa de modalidade diferente, não mais FC).

Por site grande (n≥50, ambas classes≥15): repeated stratified 5-fold, logreg na FC, pooled AUC. Média sobre sites.

  python -m sigma.experiments.run_within_site --atlas cc200
"""
from __future__ import annotations

import argparse
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler

from sigma import config
from sigma.experiments.braingnn_data import build_connectomes
from sigma.experiments.roiseries import load_roiseries

_ROIS = {"cc200": ("rois_cc200", "_rois_cc200.1D"), "cc400": ("rois_cc400", "_rois_cc400.1D")}


def _within(X, y, n_splits=5, n_rep=10, seed=0, C=0.01):
    """Repeated stratified k-fold DENTRO do conjunto → pooled AUC (média sobre repetições)."""
    aucs = []
    rkf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_rep, random_state=seed)
    fold_p, fold_y, rep = [], [], 0
    for i, (tr, te) in enumerate(rkf.split(X, y)):
        sc = StandardScaler().fit(X[tr])
        m = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(sc.transform(X[tr]), y[tr])
        fold_p.extend(m.predict_proba(sc.transform(X[te]))[:, 1].tolist()); fold_y.extend(y[te].tolist())
        if (i + 1) % n_splits == 0:                          # fim de uma repetição → pooled AUC
            if len(set(fold_y)) > 1:
                aucs.append(roc_auc_score(fold_y, fold_p))
            fold_p, fold_y = [], []
    return float(np.mean(aucs)), float(np.std(aucs))


def main(atlas="cc200", strategy="filt_global", min_n=50, min_cls=15):
    sub, suffix = _ROIS[atlas]
    data = load_roiseries(str(config.DATA_ROOT / "ABIDE_I" / "cpac" / strategy / sub),
                          str(config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv"),
                          suffix, fd_thresh=config.FD_THRESH)
    y, sites = data["y"], data["sites"]
    fc, _ = build_connectomes(data["ts"], tag=f"{atlas}_{strategy}")
    iu = np.triu_indices(fc.shape[1], k=1)
    FC = np.nan_to_num(fc[:, iu[0], iu[1]])
    print(f"[within] {atlas}: {len(y)} suj · {len(set(sites))} sites · teto LOSO={0.724} · random-mix={0.73}\n",
          flush=True)
    print(f"{'site':<12} {'n':>4} {'ASD/TD':>8} {'within-AUC':>12}")
    print("-" * 40)
    aucs, ns = [], []
    for s in sorted(set(sites)):
        idx = np.where(sites == s)[0]
        ys = y[idx]
        if len(idx) < min_n or min( (ys == 1).sum(), (ys == 0).sum()) < min_cls:
            continue
        a, sd = _within(FC[idx], ys)
        print(f"{s:<12} {len(idx):>4} {int((ys==1).sum())}/{int((ys==0).sum()):<4} {a:>8.3f}±{sd:.3f}", flush=True)
        aucs.append(a); ns.append(len(idx))
    wa = np.average(aucs, weights=ns)
    print("-" * 40)
    print(f"{'MÉDIA (pond n)':<12} {sum(ns):>4} {'':>8} {wa:>8.3f}", flush=True)
    print(f"\nDIAGNÓSTICO: within-site médio {wa:.3f} vs LOSO 0.724 → "
          f"{'≫ teto: heterogeneidade de SITE é o gargalo (→ coorte harmonizada)' if wa > 0.80 else 'similar: SINAL fraco da FC é o gargalo (→ modalidade diferente, não FC)'}",
          flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", choices=list(_ROIS), default="cc200")
    ap.add_argument("--strategy", default="filt_global")
    ap.add_argument("--min-n", dest="min_n", type=int, default=50)
    t0 = time.time()
    main(**vars(ap.parse_args()))
    print(f"\n[done] {time.time()-t0:.0f}s", flush=True)
