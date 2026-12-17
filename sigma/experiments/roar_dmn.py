"""ROAR (RemOve And Retrain, Hooker et al. 2019) sob LOSO — valida CAUSALMENTE o achado DMN.

Ideia: se as arestas que a interpretabilidade destaca são de fato críticas, REMOVÊ-LAS e RE-TREINAR do zero
deve derrubar a AUC muito mais do que remover arestas aleatórias. Adotado do paper de 0.98 (Vidya/eClinicalMed)
— a única peça reaproveitável deles — mas aqui feito **leakage-free e sob LOSO** (eles fazem em CV site-mixed).

Dois testes (logreg na FC Pearson, CPU):
(A) ROAR CONTÍNUO: importância = |Stouffer-Z ASD−TD cross-site| ajustada SÓ no treino; remove top-p% (dropa
    colunas ≡ substituir por valor não-informativo p/ modelo linear); re-treina; AUC pooled. Controle: top vs
    ALEATÓRIO. Assinatura ROAR = a curva top cai íngreme, a aleatória cai devagar → importância concentrada.
(B) ROAR POR REDE (Yeo-7): remove TODAS as arestas de cada rede (qualquer endpoint na rede), re-treina, mede
    a queda de AUC; controle aleatório de mesmo nº. A rede cuja remoção MAIS derruba = causalmente crítica.
    Hipótese: DMN/Limbic(social)/Visual/Cerebelo no topo (= o achado validado por permutação).
"""
from __future__ import annotations

import argparse
import time

import numpy as np
from joblib import Parallel, delayed
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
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
_ROIS = {"cc200": ("rois_cc200", "_rois_cc200.1D"), "cc400": ("rois_cc400", "_rois_cc400.1D")}


def _stouffer_Z(X, y, sites, tr):
    """|Stouffer-Z| ASD−TD cross-site, ajustado SÓ no treino (leakage-free). (F,)"""
    Ts = []
    for s in np.unique(sites[tr]):
        m = tr[sites[tr] == s]
        a, t = m[y[m] == 1], m[y[m] == 0]
        if len(a) < 3 or len(t) < 3:
            continue
        tv, _ = stats.ttest_ind(X[a], X[t], axis=0, equal_var=False)
        Ts.append(np.nan_to_num(tv))
    return np.abs(np.array(Ts).mean(0) * np.sqrt(len(Ts)))


def _one_fold(X, y, sites, train_sites, test_site, keep_fn, C):
    tr = np.where(np.isin(sites, list(train_sites)))[0]
    te = np.where(sites == test_site)[0]
    keep = keep_fn(tr)
    sc = StandardScaler().fit(X[tr][:, keep])
    clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(sc.transform(X[tr][:, keep]), y[tr])
    return clf.predict_proba(sc.transform(X[te][:, keep]))[:, 1].tolist(), y[te].tolist()


def _loso_auc(X, y, sites, splits, keep_fn, C=0.01, n_jobs=-1):
    """LOSO PARALELO (joblib threads nos folds; X compartilhado, sem pickle): pooled AUC."""
    res = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(_one_fold)(X, y, sites, ts, tst, keep_fn, C) for tst, ts in splits)
    allp = [p for r in res for p in r[0]]; ally = [q for r in res for q in r[1]]
    return roc_auc_score(np.array(ally), np.array(allp))


def run(atlas="cc200", strategy="filt_global", ps=(0.0, 0.05, 0.1, 0.2, 0.4), C=0.01):
    sub, suffix = _ROIS[atlas]
    data = load_roiseries(str(config.DATA_ROOT / "ABIDE_I" / "cpac" / strategy / sub),
                          str(config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv"),
                          suffix, fd_thresh=config.FD_THRESH)
    y, sites = data["y"], data["sites"]
    fc, _ = build_connectomes(data["ts"], tag=f"{atlas}_{strategy}")
    iu = np.triu_indices(fc.shape[1], k=1)
    X = np.stack([m[iu] for m in fc]).astype(np.float32)
    F = X.shape[1]
    yeo = build_yeo_for_atlas(atlas, n_networks=7).astype(int)
    edge_net = np.stack([yeo[iu[0]], yeo[iu[1]]])                 # (2,F) rede de cada endpoint
    splits = loso_splits(sorted(set(sites)))
    rng = np.random.default_rng(0)
    print(f"[setup] {atlas}: {len(y)} suj · {F} arestas · {len(splits)} folds (CPU)", flush=True)

    # (A) ROAR contínuo: top-importância vs aleatório
    print("\n=== (A) ROAR contínuo — remover top-p% discriminantes, re-treinar (LOSO) ===", flush=True)
    print(f"{'p removido':<12}{'top-import AUC':>16}{'aleatório AUC':>15}", flush=True)
    for p in ps:
        k = int(p * F)
        def keep_top(tr, k=k):
            if k == 0:
                return np.arange(F)
            Z = _stouffer_Z(X, y, sites, tr)
            drop = np.argsort(-Z)[:k]
            return np.setdiff1d(np.arange(F), drop)
        rand_cols = np.arange(F) if k == 0 else np.setdiff1d(np.arange(F), rng.choice(F, k, replace=False))
        def keep_rand(tr, c=rand_cols):
            return c
        a_top = _loso_auc(X, y, sites, splits, keep_top, C)
        a_rnd = _loso_auc(X, y, sites, splits, keep_rand, C) if p > 0 else a_top
        print(f"{p:<12}{a_top:>16.3f}{a_rnd:>15.3f}", flush=True)

    # (B) ROAR por rede Yeo: qual rede, removida, mais derruba?
    base = _loso_auc(X, y, sites, splits, lambda tr: np.arange(F), C)
    print(f"\n=== (B) ROAR por REDE (Yeo-7) — remover todas as arestas da rede, re-treinar. base AUC={base:.3f} ===",
          flush=True)
    print(f"{'rede removida':<18}{'AUC':>8}{'queda':>8}{'#arestas':>10}{'aleat.AUC':>11}", flush=True)
    rows = []
    for net in range(8):
        mask = (edge_net[0] == net) | (edge_net[1] == net)        # arestas tocando a rede
        n_e = int(mask.sum())
        if n_e == 0:
            continue
        keep_net = np.where(~mask)[0]
        a_net = _loso_auc(X, y, sites, splits, lambda tr, kn=keep_net: kn, C)
        keep_r = np.setdiff1d(np.arange(F), rng.choice(F, n_e, replace=False))
        a_r = _loso_auc(X, y, sites, splits, lambda tr, kr=keep_r: kr, C)
        rows.append((YEO7[net], a_net, base - a_net, n_e, a_r))
    for nm, a, drop, n_e, a_r in sorted(rows, key=lambda r: -r[2]):
        print(f"{nm:<18}{a:>8.3f}{drop:>8.3f}{n_e:>10}{a_r:>11.3f}", flush=True)
    print("\nCRITÉRIO: se remover DMN/Limbic/Visual/Cerebelo derruba MAIS que aleatório de mesmo nº → "
          "essas redes são CAUSALMENTE discriminantes (confirma o achado por permutação).", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", choices=list(_ROIS), default="cc200")
    ap.add_argument("--strategy", default="filt_global")
    ap.add_argument("--C", type=float, default=0.01)
    t0 = time.time()
    run(**vars(ap.parse_args()))
    print(f"\n[done] {time.time()-t0:.0f}s", flush=True)
