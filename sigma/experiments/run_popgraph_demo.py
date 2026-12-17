"""Grafo populacional DEMOGRÁFICO (Parisot) — arestas por sexo+idade, nó = FC. Versão correta.

Ablação 3 vias sob LOSO transdutivo: sem grafo · grafo demográfico COM site · grafo demográfico
SEM site (a ideia do George: demografia menos a assinatura de scanner). Treino na GPU.

Uso: python -m sigma.experiments.run_popgraph_demo --atlas cc400 --strategy nofilt_noglobal --age-tol 2
"""
from __future__ import annotations

import argparse

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from sigma import config
from sigma.experiments.roiseries import load_roiseries
from sigma.experiments.extract import FeatureExtractionTools
from sigma.experiments.run_popgraph import _project_fold
from sigma.eval.loso import loso_splits
from sigma.eval.stats import delong_roc_test
from sigma.models.population_graph import PopulationGraphLearner, build_demographic_adjacency

_ROIS = {"cc400": ("rois_cc400", "_rois_cc400.1D"), "cc200": ("rois_cc200", "_rois_cc200.1D")}


def _train_fold(Xn_np, d, y, tr_mask, adj, device, epochs=250, seed=0):
    config.setup_determinism(seed)
    Xn = torch.as_tensor(Xn_np, device=device)
    yt = torch.as_tensor(y, dtype=torch.long, device=device)
    trm = torch.as_tensor(tr_mask, dtype=torch.bool, device=device)
    A = None if adj is None else adj.to(device)
    model = PopulationGraphLearner(d, use_graph=False, dropout=0.3).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2, weight_decay=1e-4)
    for _ in range(epochs):
        model.train(); opt.zero_grad()
        logits, _ = model(Xn, adj=A)
        F.cross_entropy(logits[trm], yt[trm]).backward(); opt.step()
    model.eval()
    with torch.no_grad():
        return torch.softmax(model(Xn, adj=A)[0], 1)[:, 1].cpu().numpy()


def main(atlas="cc400", strategy="nofilt_noglobal", age_tol=2.0, n_jobs=-1):
    config.setup_determinism()
    sub, suffix = _ROIS[atlas]
    tag = f"{atlas}_{strategy}"
    rois_dir = str(config.DATA_ROOT / "ABIDE_I" / "cpac" / strategy / sub)
    pheno = str(config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv")

    print(f"[1/3] {tag}: FC (nó) + demografia (arestas) ...")
    data = load_roiseries(rois_dir, pheno, suffix, fd_thresh=config.FD_THRESH)
    ext = FeatureExtractionTools(data_dir="-", cache_dir=str(config.OUTPUTS / "cache"), n_jobs=n_jobs)
    FC = ext.extract_families(data["ts"], tag=tag)["FC"]
    y, sites, age, sex = (np.asarray(data["y"]), np.asarray(data["sites"]),
                          data["age"], data["sex"])
    print(f"      FC {FC.shape} | sexo M/F={int((sex==1).sum())}/{int((sex==2).sum())} "
          f"| idade {age.min():.0f}-{age.max():.0f}")

    A_with = build_demographic_adjacency(age, sex, sites, mode="with_site", age_tol=age_tol)
    A_excl = build_demographic_adjacency(age, sex, sites, mode="exclude_site", age_tol=age_tol)
    variants = {"no_graph": None, "demo_with_site": A_with, "demo_exclude_site": A_excl}
    probs = {k: np.zeros(len(y)) for k in variants}

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[2/3] LOSO transdutivo (device={device}) ...")
    for i, (test_site, train_sites) in enumerate(loso_splits(sorted(set(sites))), 1):
        tr_mask = np.isin(sites, list(train_sites))
        te = sites == test_site
        Xn, d = _project_fold(FC, tr_mask)
        for name, adj in variants.items():
            probs[name][te] = _train_fold(Xn, d, y, tr_mask, adj, device)[te]
        print(f"  fold {i}/{len(set(sites))} {test_site} ok", flush=True)

    print("\n[3/3] resultados (dx-AUC LOSO; DeLong vs no_graph):\n")
    base = roc_auc_score(y, probs["no_graph"])
    rows = []
    for name in variants:
        auc = roc_auc_score(y, probs[name])
        if name == "no_graph":
            print(f"  {name:20s} {auc:.3f}"); rows.append((name, auc, np.nan, np.nan)); continue
        _, _, _, p = delong_roc_test(y, probs["no_graph"], probs[name])
        print(f"  {name:20s} {auc:.3f}   Δ={auc-base:+.3f}  DeLong p={p:.4f}")
        rows.append((name, auc, auc - base, p))

    out = config.OUTPUTS / "popgraph"; out.mkdir(parents=True, exist_ok=True)
    import pandas as pd
    pd.DataFrame(rows, columns=["variant", "dx_auc", "delta", "delong_p"]).to_csv(
        out / f"popgraph_demo_{tag}.csv", index=False)
    print(f"\nsalvo em {out}/popgraph_demo_{tag}.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", choices=list(_ROIS), default="cc400")
    ap.add_argument("--strategy", default="nofilt_noglobal")
    ap.add_argument("--age-tol", type=float, default=2.0)
    ap.add_argument("--n-jobs", type=int, default=-1)
    a = ap.parse_args()
    main(atlas=a.atlas, strategy=a.strategy, age_tol=a.age_tol, n_jobs=a.n_jobs)
