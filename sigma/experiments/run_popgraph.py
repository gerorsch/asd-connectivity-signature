"""Grafo populacional aprendível site-penalizado — ablação de 3 vias sob LOSO transdutivo.

LOSO transdutivo (leakage-free): todos os sujeitos são nós; o teste entra NÃO-rotulado (usa X, nunca y);
a perda só nos rótulos de treino. Features de nó = FC reduzida por PCA (ajustado no treino do fold).

Vias: (1) sem grafo (MLP) · (2) grafo aprendido ingênuo (λ=0) · (3) grafo aprendido site-penalizado (λ>0).
Uso: python -m sigma.experiments.run_popgraph --atlas cc400 --strategy nofilt_noglobal --lam 1.0
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

from sigma import config
from sigma.experiments.roiseries import load_roiseries
from sigma.experiments.extract import FeatureExtractionTools
from sigma.eval.loso import loso_splits
from sigma.eval.stats import delong_roc_test
from sigma.models.population_graph import PopulationGraphLearner, same_site_edge_mass

_ROIS = {"cc400": ("rois_cc400", "_rois_cc400.1D"), "cc200": ("rois_cc200", "_rois_cc200.1D")}


def _project_fold(X, tr_mask, seed=0, pca_dim=200):
    """PCA leakage-free (ajuste só no treino) → projeta TODOS os nós uma vez por fold."""
    d = min(pca_dim, int(tr_mask.sum()) - 1, X.shape[1])
    sc = StandardScaler().fit(X[tr_mask])
    pca = PCA(n_components=d, random_state=seed).fit(sc.transform(X[tr_mask]))
    return pca.transform(sc.transform(X)).astype(np.float32), d


def _train_fold(Xn_np, d, y, site_codes, tr_mask, use_graph, lam, device,
                epochs=250, seed=0):
    """Treina na GPU (modelo torch: MLP + adjacência N×N + propagação)."""
    config.setup_determinism(seed)
    Xn = torch.as_tensor(Xn_np, device=device)
    yt = torch.as_tensor(y, dtype=torch.long, device=device)
    st = torch.as_tensor(site_codes, dtype=torch.long, device=device)
    trm = torch.as_tensor(tr_mask, dtype=torch.bool, device=device)

    model = PopulationGraphLearner(d, use_graph=use_graph, dropout=0.3).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2, weight_decay=1e-4)
    for _ in range(epochs):
        model.train(); opt.zero_grad()
        logits, A = model(Xn)
        loss = F.cross_entropy(logits[trm], yt[trm])
        if use_graph and lam > 0:
            loss = loss + lam * same_site_edge_mass(A, st)
        loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        return torch.softmax(model(Xn)[0], 1)[:, 1].cpu().numpy()


def main(atlas="cc400", strategy="nofilt_noglobal", lam=1.0, n_jobs=-1):
    config.setup_determinism()
    sub, suffix = _ROIS[atlas]
    tag = f"{atlas}_{strategy}"
    rois_dir = str(config.DATA_ROOT / "ABIDE_I" / "cpac" / strategy / sub)
    pheno = str(config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv")

    print(f"[1/3] {tag}: FC + y/sites ...")
    data = load_roiseries(rois_dir, pheno, suffix, fd_thresh=config.FD_THRESH)
    ext = FeatureExtractionTools(data_dir="-", cache_dir=str(config.OUTPUTS / "cache"), n_jobs=n_jobs)
    FC = ext.extract_families(data["ts"], tag=tag)["FC"]
    y, sites = np.asarray(data["y"]), np.asarray(data["sites"])
    site_codes = np.unique(sites, return_inverse=True)[1]
    print(f"      FC {FC.shape} | sites {len(set(sites))}")

    variants = {"no_graph": (False, 0.0), "learned_naive": (True, 0.0),
                f"learned_site_pen(λ={lam})": (True, lam)}
    probs = {k: np.zeros(len(y)) for k in variants}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[2/3] LOSO transdutivo (3 vias por fold) — device={device} ...")
    for i, (test_site, train_sites) in enumerate(loso_splits(sorted(set(sites))), 1):
        tr_mask = np.isin(sites, list(train_sites))
        te = sites == test_site
        Xn, d = _project_fold(FC, tr_mask)                 # PCA uma vez por fold
        for name, (use_graph, l) in variants.items():
            p = _train_fold(Xn, d, y, site_codes, tr_mask, use_graph, l, device)
            probs[name][te] = p[te]
        print(f"  fold {i}/{len(set(sites))} {test_site} ok", flush=True)

    print("\n[3/3] resultados (dx-AUC LOSO; DeLong vs no_graph):\n")
    base = roc_auc_score(y, probs["no_graph"])
    rows = []
    for name in variants:
        auc = roc_auc_score(y, probs[name])
        if name == "no_graph":
            print(f"  {name:26s} {auc:.3f}"); rows.append((name, auc, np.nan, np.nan)); continue
        _, _, _, p = delong_roc_test(y, probs["no_graph"], probs[name])
        print(f"  {name:26s} {auc:.3f}   Δ={auc-base:+.3f}  DeLong p={p:.4f}")
        rows.append((name, auc, auc - base, p))

    out = config.OUTPUTS / "popgraph"; out.mkdir(parents=True, exist_ok=True)
    import pandas as pd
    pd.DataFrame(rows, columns=["variant", "dx_auc", "delta", "delong_p"]).to_csv(
        out / f"popgraph_{tag}.csv", index=False)
    print(f"\nsalvo em {out}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", choices=list(_ROIS), default="cc400")
    ap.add_argument("--strategy", default="nofilt_noglobal")
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--n-jobs", type=int, default=-1)
    a = ap.parse_args()
    main(atlas=a.atlas, strategy=a.strategy, lam=a.lam, n_jobs=a.n_jobs)
