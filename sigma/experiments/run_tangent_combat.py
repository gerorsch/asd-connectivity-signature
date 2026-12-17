"""Harmonização de site NA GEOMETRIA DA COVARIÂNCIA (tangent) vs na FC-Pearson crua — a ORDEM importa?

Hipótese (George): remover site ANTES/mais-perto-do-sinal preserva dx melhor que remover na FC crua, porque a
correlação é não-linear e a harmonização tardia pode não desfazer o site sem dano colateral. A única operação
bem-posta que trata o sinal E muda a FC é no nível da COVARIÂNCIA (amplitude por-ROI é invisível ao Pearson).
Testamos harmonizar no TANGENT (logm-cov, log-euclidiano) vs na Pearson, ambos ComBat leakage-free.

Por fold LOSO (leakage-free): ComBat fit no treino, teste harmonizado das próprias features; covar=SEXO
(conhecido no teste; dx/idade NÃO). StandardScaler(fit treino)+logreg. Reusa _features auditado (run_tangent_loso)
e harmonize_loso/site_effect_score auditados. Os embeddings tangent-harmonizados servem de sinal TRATADO p/ os
modelos downstream.

  python -m sigma.experiments.run_tangent_combat --atlas cc200
"""
from __future__ import annotations

import argparse
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from sigma import config
from sigma.eval.loso import loso_splits
from sigma.experiments.roiseries import load_roiseries
from sigma.experiments.run_tangent_loso import _features

from tools.harmonization import harmonize_loso, site_effect_score

_ROIS = {"cc200": ("rois_cc200", "_rois_cc200.1D"), "cc400": ("rois_cc400", "_rois_cc400.1D")}


def _eval(X, y, sites, sex, splits, mode, C=0.01, want_site=False):
    allp, ally, foldauc = [], [], []
    site_b, site_a = [], []
    for test_site, train_sites in splits:
        tr = np.where(np.isin(sites, list(train_sites)))[0]
        te = np.where(sites == test_site)[0]
        Xtr, Xte = harmonize_loso(X[tr], sites[tr], X[te], sites[te], mode=mode,
                                  covars_train=sex[tr][:, None], covars_test=sex[te][:, None])
        if want_site:
            site_b.append(site_effect_score(X[tr], sites[tr]))
            site_a.append(site_effect_score(Xtr, sites[tr]))
        sc = StandardScaler().fit(Xtr)
        clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(sc.transform(Xtr), y[tr])
        p = clf.predict_proba(sc.transform(Xte))[:, 1]
        allp.extend(p.tolist()); ally.extend(y[te].tolist())
        if len(set(y[te].tolist())) > 1:
            foldauc.append(roc_auc_score(y[te], p))
    allp, ally = np.array(allp), np.array(ally)
    r = dict(pooled=roc_auc_score(ally, allp), mean_fold=float(np.mean(foldauc)),
             acc=accuracy_score(ally, (allp >= 0.5).astype(int)))
    if want_site:
        r["site_before"], r["site_after"] = float(np.mean(site_b)), float(np.mean(site_a))
    return r


def run(atlas="cc200", strategy="filt_global", smoke=0):
    sub, suffix = _ROIS[atlas]
    data = load_roiseries(str(config.DATA_ROOT / "ABIDE_I" / "cpac" / strategy / sub),
                          str(config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv"),
                          suffix, fd_thresh=config.FD_THRESH)
    y, sites, ts = data["y"], data["sites"], data["ts"]
    sex = (data["sex"] == 2).astype(np.float32)
    tag = f"{atlas}_{strategy}"
    reps = {"pearson": _features(ts, "correlation", tag), "tangent": _features(ts, "tangent", tag)}
    splits = loso_splits(sorted(set(sites)))
    if smoke:
        splits = splits[:smoke]
    print(f"[setup] {atlas}: {len(y)} suj · pearson D={reps['pearson'].shape[1]} · "
          f"tangent D={reps['tangent'].shape[1]} · {len(splits)} folds", flush=True)
    print(f"\n{'rep + cond':<22} {'pooled':>8} {'mean-fold':>10} {'acc':>7} {'site→':>12}")
    print("-" * 62)
    for rep, X in reps.items():
        X = np.nan_to_num(X)
        for mode in ("none", "leakfree"):
            r = _eval(X, y, sites, sex, splits, mode, want_site=(mode == "leakfree"))
            st = f"{r['site_before']:.2f}→{r['site_after']:.2f}" if mode == "leakfree" else "—"
            print(f"{rep+' '+mode:<22} {r['pooled']:>8.3f} {r['mean_fold']:>10.3f} {r['acc']:>7.3f} {st:>12}",
                  flush=True)
    print(f"\nRef: Pearson+ComBat cc400 dx~0.767. CRITÉRIO: tangent+ComBat > pearson+ComBat → ordem importa.",
          flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", choices=list(_ROIS), default="cc200")
    ap.add_argument("--strategy", default="filt_global")
    ap.add_argument("--smoke", type=int, default=0)
    t0 = time.time()
    run(**vars(ap.parse_args()))
    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)
