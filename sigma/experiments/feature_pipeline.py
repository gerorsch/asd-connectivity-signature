"""Passo 1 — pipeline NÃO-GNN baseado em features: baseline linear + remoção de movimento + seleção
por estabilidade cross-site. Testa a hipótese: separar sinal de ruído-de-site bate a baseline linear?

- DIAGNÓSTICO DE MOVIMENTO: FD sozinho prevê ASD sob LOSO? (se >0.5, movimento é confound).
- REMOÇÃO DE MOVIMENTO: regride FD de cada feature de FC (leakage-free: ajusta no treino, aplica no teste).
- SELEÇÃO POR ESTABILIDADE: por feature, t de ASD−TD POR SITE de treino → Stouffer Z = mean(t)·√M. Features
  cujo sinal CANCELA entre sites → Z≈0 (ruído de site, descartado); consistentes → |Z| alto (sinal). Top-K.
- CLASSIFICADOR: logreg L2 (o "tough-to-beat baseline"). Tudo LOSO leakage-free.

Reporta AUC mean-fold/pooled/acc para {todas features, top-K} × {sem, com remoção de movimento}, e mapeia
as features estáveis globais para redes Yeo (coincidem com a estrutura DMN?).
"""
from __future__ import annotations

import json

import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from sigma import config
from sigma._reuse import ensure_reuse_on_path
from sigma.eval.loso import loso_splits
from sigma.experiments.braingnn_data import build_connectomes
from sigma.experiments.roiseries import load_roiseries

ensure_reuse_on_path()
from tools.atlas_coords import build_yeo_for_atlas  # noqa: E402

YEO7 = {0: "Subcort/Cereb", 1: "Visual", 2: "Somatomotor", 3: "DorsalAttn",
        4: "VentralAttn(Sal)", 5: "Limbic", 6: "Control(CEN)", 7: "Default(DMN)"}


def _vectorize(fc):
    iu = np.triu_indices(fc.shape[1], k=1)
    return np.stack([m[iu] for m in fc]).astype(np.float32), iu


def _motion_residualize(X, fd, tr_idx):
    """Regride FD (linear) de cada feature; ajusta no treino, aplica a tudo. Leakage-free."""
    f_tr = fd[tr_idx]
    fc_ = f_tr - f_tr.mean()
    denom = (fc_ ** 2).sum() + 1e-8
    Xtr = X[tr_idx]
    b = (fc_[:, None] * (Xtr - Xtr.mean(0))).sum(0) / denom    # slope por feature
    a = Xtr.mean(0) - b * f_tr.mean()                          # intercepto
    return (X - (a + b * fd[:, None])).astype(np.float32)


def _stability_Z(X, y, sites, train_sites):
    """Stouffer cross-site: t de ASD−TD por site de treino → Z = mean_s(t)·√M. (F,)"""
    Ts = []
    for s in train_sites:
        a = (sites == s) & (y == 1); t = (sites == s) & (y == 0)
        if a.sum() < 3 or t.sum() < 3:
            continue
        tv, _ = stats.ttest_ind(X[a], X[t], axis=0, equal_var=False)
        Ts.append(np.nan_to_num(tv))
    Ts = np.array(Ts)
    return Ts.mean(0) * np.sqrt(len(Ts))


def _loso(X, y, sites, fd, select_K=None, remove_motion=False, C=0.01):
    fold_auc, allp, ally = [], [], []
    for test_site, train_sites in loso_splits(sorted(set(sites))):
        tr = np.where(np.isin(sites, train_sites))[0]
        te = np.where(sites == test_site)[0]
        Xr = _motion_residualize(X, fd, tr) if remove_motion else X
        if select_K is not None:
            Z = _stability_Z(Xr, y, sites, train_sites)
            feat = np.argsort(-np.abs(Z))[:select_K]
        else:
            feat = np.arange(Xr.shape[1])
        sc = StandardScaler().fit(Xr[tr][:, feat])
        clf = LogisticRegression(C=C, max_iter=2000).fit(sc.transform(Xr[tr][:, feat]), y[tr])
        p = clf.predict_proba(sc.transform(Xr[te][:, feat]))[:, 1]
        au = roc_auc_score(y[te], p) if len(set(y[te])) > 1 else np.nan
        fold_auc.append(au); allp.extend(p); ally.extend(y[te])
    allp, ally = np.array(allp), np.array(ally)
    return dict(mean_fold=float(np.nanmean(fold_auc)), pooled=float(roc_auc_score(ally, allp)),
                acc=float(accuracy_score(ally, (allp >= 0.5).astype(int))))


def run(atlas="cc200", strategy="filt_global"):
    sub = {"cc200": ("rois_cc200", "_rois_cc200.1D"), "cc400": ("rois_cc400", "_rois_cc400.1D")}[atlas]
    data = load_roiseries(str(config.DATA_ROOT / "ABIDE_I" / "cpac" / strategy / sub[0]),
                          str(config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv"),
                          sub[1], fd_thresh=config.FD_THRESH)
    y, sites, fd = data["y"], data["sites"], data["fd"]
    fc, _ = build_connectomes(data["ts"], tag=f"{atlas}_{strategy}")
    X, iu = _vectorize(fc)
    print(f"[setup] {len(y)} sujeitos · {X.shape[1]} features FC · {len(set(sites))} sites", flush=True)

    # diagnóstico de movimento: FD sozinho
    fdo = _loso(fd[:, None], y, sites, fd, select_K=None, remove_motion=False)
    print(f"\n[MOVIMENTO] FD sozinho LOSO: mean-fold={fdo['mean_fold']:.3f} pooled={fdo['pooled']:.3f} "
          f"acc={fdo['acc']:.3f}  → {'CONFOUND (FD prevê ASD)' if fdo['pooled'] > 0.55 else 'fraco'}", flush=True)

    # factorial
    print("\n=== AUC LOSO (logreg) ===", flush=True)
    print(f"{'config':<34}{'mean-fold':>10}{'pooled':>9}{'acc':>8}", flush=True)
    results = {"fd_only": fdo}
    for rm in (False, True):
        for K in (None, 2000, 1000, 500, 200):
            r = _loso(X, y, sites, fd, select_K=K, remove_motion=rm, C=0.01)
            name = ("all" if K is None else f"top{K}") + ("+motionrm" if rm else "")
            results[name] = r
            print(f"{name:<34}{r['mean_fold']:>10.3f}{r['pooled']:>9.3f}{r['acc']:>8.3f}", flush=True)

    # features estáveis globais → redes Yeo (coincidem com DMN?)
    Zg = _stability_Z(X, y, sites, sorted(set(sites)))
    yeo = build_yeo_for_atlas(atlas, n_networks=7).astype(int)
    topg = np.argsort(-np.abs(Zg))[:500]
    n = 8; S = np.zeros((n, n)); Cnt = np.zeros((n, n))
    for idx in topg:
        i, j = iu[0][idx], iu[1][idx]
        a, b = yeo[i], yeo[j]
        S[a, b] += abs(Zg[idx]); Cnt[a, b] += 1
        if a != b:
            S[b, a] += abs(Zg[idx]); Cnt[b, a] += 1
    netimp = np.divide(S, Cnt, out=np.zeros_like(S), where=Cnt > 0)
    pairs = [(YEO7[a], YEO7[b], round(float(netimp[a, b]), 2), int(Cnt[a, b]))
             for a in range(n) for b in range(a, n) if Cnt[a, b] > 0]
    pairs.sort(key=lambda t: -t[2])
    print("\n[FEATURES ESTÁVEIS top-500 → redes Yeo] (importância média |Z|, nº arestas):", flush=True)
    for a, b, v, c in pairs[:12]:
        print(f"  {a:<16}× {b:<16} |Z|={v:<6} n={c}", flush=True)

    (config.OUTPUTS / f"feature_pipeline_{atlas}_{strategy}.json").write_text(
        json.dumps({"results": results, "stable_net_pairs": pairs}, indent=2))
    print(f"\n[saved] feature_pipeline_{atlas}_{strategy}.json", flush=True)
    return results


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", default="cc200")
    ap.add_argument("--strategy", default="filt_global")
    run(**vars(ap.parse_args()))
