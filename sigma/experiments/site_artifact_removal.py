"""VALIDAÇÃO da TÉCNICA de remoção de ARTEFATO DE SITE (CPU-bound) — a ideia do George.

Pergunta: dá para REMOVER artefato de site? (não é sobre melhorar AUC de ASD.) Identifica arestas de FC:
  - MUITO site-varying (eta² alto numa ANOVA entre sites = variação de aquisição), E
  - POUCO diagnósticas (|Z| de Stouffer ASD−TD baixo).
Remove uma fração p e mede DUAS decodabilidades por validação cruzada:
  - SITE (site_effect_score): deve CAIR se o artefato foi removido (chance ≈ 1/nº sites).
  - DIAGNÓSTICO (AUC ASD): deve se PRESERVAR (não removemos sinal de ASD).
CONTROLE: remove p% ALEATÓRIO das não-diagnósticas — o alvo-site deve derrubar SITE mais que o aleatório
para o mesmo nº de arestas. Nada de GPU/torch.
"""
from __future__ import annotations

import json

import numpy as np
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sigma import config
from sigma._reuse import ensure_reuse_on_path
from sigma.experiments.braingnn_data import build_connectomes
from sigma.experiments.roiseries import load_roiseries

ensure_reuse_on_path()
from tools.harmonization import site_effect_score  # noqa: E402

_ROIS = {"cc200": ("rois_cc200", "_rois_cc200.1D"), "cc400": ("rois_cc400", "_rois_cc400.1D")}


def _diag_auc(X, y, seed=0):
    """Decodabilidade do DIAGNÓSTICO: AUC CV (PCA+logreg) de prever ASD a partir de X."""
    n = int(min(50, X.shape[1], X.shape[0] - 1))
    clf = make_pipeline(StandardScaler(), PCA(n_components=n), LogisticRegression(max_iter=500, random_state=seed))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    return float(cross_val_score(clf, X, y, cv=cv, scoring="roc_auc").mean())


def _site_eta2(X, sites):
    """eta² por feature (ANOVA entre sites): fração da variância explicada pelo site. (F,)"""
    grand = X.mean(0)
    ss_tot = ((X - grand) ** 2).sum(0) + 1e-12
    ss_bet = np.zeros(X.shape[1])
    for s in np.unique(sites):
        m = sites == s
        ss_bet += m.sum() * (X[m].mean(0) - grand) ** 2
    return ss_bet / ss_tot


def _diag_Z(X, y, sites):
    """Stouffer cross-site: |t| ASD−TD por site → Z combinado (robusto a site). (F,)"""
    Ts = []
    for s in np.unique(sites):
        a = (sites == s) & (y == 1); t = (sites == s) & (y == 0)
        if a.sum() < 3 or t.sum() < 3:
            continue
        tv, _ = stats.ttest_ind(X[a], X[t], axis=0, equal_var=False)
        Ts.append(np.nan_to_num(tv))
    return np.abs(np.array(Ts).mean(0) * np.sqrt(len(Ts)))


def run(atlas="cc200", strategy="filt_global", ps=(0.0, 0.1, 0.2, 0.3, 0.5)):
    sub, suffix = _ROIS[atlas]
    data = load_roiseries(str(config.DATA_ROOT / "ABIDE_I" / "cpac" / strategy / sub),
                          str(config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv"),
                          suffix, fd_thresh=config.FD_THRESH)
    y, sites = data["y"], data["sites"]
    fc, _ = build_connectomes(data["ts"], tag=f"{atlas}_{strategy}")
    iu = np.triu_indices(fc.shape[1], k=1)
    X = np.stack([m[iu] for m in fc]).astype(np.float32)
    F = X.shape[1]
    print(f"[setup] {atlas}: {len(y)} sujeitos · {F} arestas · {len(set(sites))} sites · chance-site≈{1/len(set(sites)):.3f}",
          flush=True)

    # identifica arestas de artefato de site (site-varying × não-diagnóstico) sobre todos os dados
    eta = _site_eta2(X, sites)
    dz = _diag_Z(X, y, sites)
    low_diag = np.where(dz < np.median(dz))[0]                 # metade menos diagnóstica
    order_site = low_diag[np.argsort(-eta[low_diag])]          # dela, as mais site-varying
    print(f"[eta²] arestas não-diagnósticas: {len(low_diag)} · eta²-site médio delas="
          f"{eta[low_diag].mean():.3f} (top artefato eta²={eta[order_site[:100]].mean():.3f})", flush=True)

    rng = np.random.default_rng(0)
    print("\n=== VALIDAÇÃO: remover artefato de site derruba a decodabilidade de SITE preservando DIAGNÓSTICO? ===",
          flush=True)
    print(f"{'config':<16}{'site_acc↓':>11}{'diag_auc→':>11}{'#removidas':>11}", flush=True)
    out = {}
    for p in ps:
        k = int(p * F)
        keep = np.ones(F, bool)
        keep[order_site[:k]] = False
        Xk = X[:, keep]
        s = site_effect_score(Xk, sites); d = _diag_auc(Xk, y)
        out[f"site_p{p}"] = dict(site_acc=s, diag_auc=d, removed=int(k))
        print(f"site p={p:<10}{s:>11.3f}{d:>11.3f}{k:>11}", flush=True)
        if p > 0:                                             # controle aleatório (das não-diagnósticas)
            keep_r = np.ones(F, bool)
            keep_r[rng.choice(low_diag, size=min(k, len(low_diag)), replace=False)] = False
            s_r = site_effect_score(X[:, keep_r], sites); d_r = _diag_auc(X[:, keep_r], y)
            out[f"rand_p{p}"] = dict(site_acc=s_r, diag_auc=d_r, removed=int(k))
            print(f"  rand p={p:<8}{s_r:>11.3f}{d_r:>11.3f}{k:>11}", flush=True)

    (config.OUTPUTS / f"site_artifact_{atlas}_{strategy}.json").write_text(json.dumps(out, indent=2))
    base = out["site_p0.0"]["site_acc"]
    print(f"\nsite_acc baseline={base:.3f}. Se cair muito (→chance {1/len(set(sites)):.3f}) preservando diag_auc, "
          f"a técnica REMOVE artefato de site.", flush=True)
    print(f"[saved] site_artifact_{atlas}_{strategy}.json", flush=True)
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", default="cc200")
    ap.add_argument("--strategy", default="filt_global")
    run(**vars(ap.parse_args()))
