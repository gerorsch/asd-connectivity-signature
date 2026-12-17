"""Escada de sanidade do EdgeTemporalNet: ISOLA se a SELEÇÃO DE ARESTAS CANDIDATAS mata o sinal.

O EdgeNet (run_edgenet.py) só vê M arestas escolhidas por |FC-média de treino| (correlações mais
FORTES). Mas a assinatura ASD confirmada por permutação é DMN-hipoconectividade between-network =
arestas de correlação BAIXA → ficam de fora do top-M. Aqui testamos, com logreg LINEAR (sem GPU, sem
arquitetura), se a seleção por |FC| já derruba o teto — separando "bug de seleção" de "washing".

Por fold LOSO (leakage-free: seleção e scaler ajustados SÓ no treino):
  (a) FC COMPLETA (todas as E arestas)              → referência ~0.72
  (b) top-M por |FC-média de treino|  (= EdgeNet)   → se cair muito, a SELEÇÃO é o gargalo
  (c) top-M por |t-stat ASD-TD| de treino           → seleção DISCRIMINATIVA, mesmo M

  python -m sigma.experiments.diag_edge_ladder --atlas cc200 --M 2000
"""
from __future__ import annotations

import argparse
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from sigma import config
from sigma.eval.loso import assert_no_site_leakage, loso_splits
from sigma.experiments.braingnn_data import build_connectomes
from sigma.experiments.roiseries import load_roiseries

_ROIS = {"cc200": ("rois_cc200", "_rois_cc200.1D"), "cc400": ("rois_cc400", "_rois_cc400.1D")}


def _vectorize(fc):
    """(S,N,N) → (S,E) triângulo superior (k=1), na MESMA ordem do EdgeNet (np.triu_indices)."""
    N = fc.shape[1]
    iu = np.triu_indices(N, k=1)
    return fc[:, iu[0], iu[1]], iu


def _sel_meanfc(X_tr, y_tr, M):
    """top-M por |média de treino| da aresta = EXATAMENTE a seleção do run_edgenet._candidate_edges."""
    score = np.abs(X_tr.mean(0))
    return np.argsort(-score)[:M]


def _sel_tstat(X_tr, y_tr, M):
    """top-M por |t-stat| ASD(1) vs TD(0) no treino (Welch, leakage-free)."""
    a, b = X_tr[y_tr == 1], X_tr[y_tr == 0]
    ma, mb = a.mean(0), b.mean(0)
    va, vb = a.var(0, ddof=1) / len(a), b.var(0, ddof=1) / len(b)
    t = (ma - mb) / np.sqrt(va + vb + 1e-12)
    return np.argsort(-np.abs(t))[:M]


def _logreg_loso(X, y, sites, splits, cols_fn, C=0.01):
    """LOSO com seleção de colunas por fold (cols_fn(X_tr,y_tr) ou None=todas). Pooled + mean-fold."""
    allp, ally, foldauc = [], [], []
    for test_site, train_sites in splits:
        assert_no_site_leakage(train_sites, test_site)
        tr = np.where(np.isin(sites, list(train_sites)))[0]
        te = np.where(sites == test_site)[0]
        Xtr, Xte = X[tr], X[te]
        if cols_fn is not None:
            cols = cols_fn(Xtr, y[tr])
            Xtr, Xte = Xtr[:, cols], Xte[:, cols]
        sc = StandardScaler().fit(Xtr)
        clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
        clf.fit(sc.transform(Xtr), y[tr])
        p = clf.predict_proba(sc.transform(Xte))[:, 1]
        allp.extend(p.tolist()); ally.extend(y[te].tolist())
        if len(set(y[te].tolist())) > 1:
            foldauc.append(roc_auc_score(y[te], p))
    allp, ally = np.array(allp), np.array(ally)
    return dict(pooled=roc_auc_score(ally, allp), mean_fold=float(np.mean(foldauc)),
                acc=accuracy_score(ally, (allp >= 0.5).astype(int)))


def main(atlas="cc200", strategy="filt_global", M=2000, C=0.01):
    sub, suffix = _ROIS[atlas]
    data = load_roiseries(str(config.DATA_ROOT / "ABIDE_I" / "cpac" / strategy / sub),
                          str(config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv"),
                          suffix, fd_thresh=config.FD_THRESH)
    y, sites = data["y"], data["sites"]
    fc, _ = build_connectomes(data["ts"], tag=f"{atlas}_{strategy}")
    X, _ = _vectorize(fc)
    splits = loso_splits(sorted(set(sites)))
    E = X.shape[1]
    print(f"[setup] {atlas}/{strategy}: {len(y)} suj · E={E} arestas · M={M} · C={C} · {len(splits)} folds\n",
          flush=True)

    rungs = [("(a) FC completa  ", None),
             ("(b) top-M |FC|   ", lambda Xtr, ytr: _sel_meanfc(Xtr, ytr, M)),
             ("(c) top-M |t-stat|", lambda Xtr, ytr: _sel_tstat(Xtr, ytr, M))]
    print(f"{'seleção':<20} {'pooled':>8} {'mean-fold':>10} {'acc':>7}")
    print("-" * 48)
    for label, fn in rungs:
        r = _logreg_loso(X, y, sites, splits, fn, C=C)
        print(f"{label:<20} {r['pooled']:>8.3f} {r['mean_fold']:>10.3f} {r['acc']:>7.3f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", choices=list(_ROIS), default="cc200")
    ap.add_argument("--strategy", default="filt_global")
    ap.add_argument("--M", type=int, default=2000)
    ap.add_argument("--C", type=float, default=0.01)
    t0 = time.time()
    main(**vars(ap.parse_args()))
    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)
