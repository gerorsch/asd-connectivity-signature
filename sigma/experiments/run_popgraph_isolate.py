"""ISOLAR o vazamento de site no grafo populacional — arestas por SITE vs por features HARMONIZADAS (ComBat).

GCN transdutivo (nós=sujeitos, features=FC PCA). Por fold: ComBat leakage-free nas features → PCA (fit treino) →
grafo populacional por 3 construções de aresta → GCN (loss só nos nós de treino) → prevê nós de teste.
Rodado sob 2 protocolos:
  - LOSO: site held-out. Aresta-SITE desconecta o teste (não há mesmo-site no treino) → grafo inútil (mostra que
    o 'benefício' do grafo de site é artefato de 5-fold). Aresta-HARMONIZADA conecta cross-site diagnóstico → honesto.
  - random (StratShuffle por site): aresta-SITE conecta teste↔mesmo-site-treino → VAZAMENTO → infla.
Aresta-modos: 'site' (mesmo-site), 'harm_knn' (kNN nas features ComBat = site isolado), 'none' (MLP, sem grafo).

  python -m sigma.experiments.run_popgraph_isolate --protocol loso
  python -m sigma.experiments.run_popgraph_isolate --protocol random
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.neighbors import kneighbors_graph
from sklearn.preprocessing import StandardScaler

from sigma import config
from sigma.eval.loso import loso_splits, stratified_val_indices
from sigma.experiments.braingnn_data import build_connectomes
from sigma.experiments.roiseries import load_roiseries
from sigma.models.pop_gcn import PopGCN

from tools.harmonization import harmonize_loso

_ROIS = {"cc200": ("rois_cc200", "_rois_cc200.1D"), "cc400": ("rois_cc400", "_rois_cc400.1D")}


def _edges(Z, sites, mode, k=10):
    """edge_index (2,E) do grafo populacional. site=mesmo-site; harm_knn/knn=kNN nas features; none=só self."""
    N = len(sites)
    if mode == "none":
        ii = np.arange(N); return np.vstack([ii, ii])          # só self-loops (vira MLP)
    if mode == "site":
        A = (sites[:, None] == sites[None, :]).astype(np.float32); np.fill_diagonal(A, 0)
    else:                                                       # knn nas features Z (harmonizadas ou não)
        A = kneighbors_graph(Z, k, mode="connectivity", include_self=False).toarray()
        A = np.maximum(A, A.T)
    src, dst = np.where(A > 0)
    return np.vstack([src, dst])


def _fold(FC, y, sites, tr, te, mode, seed, device, harmonize, epochs=200, k=10, ncomp=200):
    # ComBat leakage-free nas features de nó (site isolado se harmonize)
    if harmonize:
        Ftr, Fte = harmonize_loso(FC[tr], sites[tr], FC[te], sites[te], mode="leakfree")
        F_all = FC.copy().astype(np.float32); F_all[tr] = Ftr; F_all[te] = Fte
    else:
        F_all = FC
    pca = PCA(n_components=min(ncomp, len(tr) - 1)).fit(StandardScaler().fit(F_all[tr]).transform(F_all[tr]))
    sc = StandardScaler().fit(F_all[tr])
    Z = pca.transform(sc.transform(F_all))                     # (N, ncomp) — features de nó
    ei = torch.tensor(_edges(Z, sites, mode, k), dtype=torch.long, device=device)
    x = torch.tensor(Z, dtype=torch.float32, device=device)
    yt = torch.tensor(y, dtype=torch.long, device=device)
    tr_rel, va_rel = stratified_val_indices(y[tr], 0.1, seed)
    tr_idx = torch.tensor(tr[tr_rel], device=device); va_idx = torch.tensor(tr[va_rel], device=device)
    torch.manual_seed(seed)
    model = PopGCN(Z.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2, weight_decay=5e-4)
    best, best_state, bad = -1.0, None, 0
    for _ in range(epochs):
        model.train(); opt.zero_grad()
        out = model(x, ei)
        F.nll_loss(out[tr_idx], yt[tr_idx]).backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vp = torch.exp(model(x, ei))[va_idx, 1].cpu().numpy()
        va = roc_auc_score(y[tr[va_rel]], vp) if len(set(y[tr[va_rel]].tolist())) > 1 else 0.5
        if va > best:
            best, bad = va, 0; best_state = {kk: vv.detach().cpu().clone() for kk, vv in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 20:
                break
    if best_state:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        p = torch.exp(model(x, ei))[torch.tensor(te, device=device), 1].cpu().numpy()
    return p, y[te]


def run(atlas="cc200", strategy="filt_global", protocol="loso", seeds=None, device=None):
    seeds = seeds or [42]
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    sub, suffix = _ROIS[atlas]
    data = load_roiseries(str(config.DATA_ROOT / "ABIDE_I" / "cpac" / strategy / sub),
                          str(config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv"),
                          suffix, fd_thresh=config.FD_THRESH)
    y, sites = data["y"], data["sites"]
    fc, _ = build_connectomes(data["ts"], tag=f"{atlas}_{strategy}")
    iu = np.triu_indices(fc.shape[1], k=1)
    FC = np.nan_to_num(fc[:, iu[0], iu[1]]).astype(np.float32)
    if protocol == "loso":
        splits = [(np.where(np.isin(sites, list(trs)))[0], np.where(sites == ts)[0])
                  for ts, trs in loso_splits(sorted(set(sites)))]
    else:                                                       # random StratShuffle por site (site vaza)
        sss = StratifiedShuffleSplit(n_splits=10, test_size=0.2, random_state=0)
        splits = list(sss.split(np.zeros(len(y)), sites))
    configs = [("none", False), ("site", False), ("knn", False), ("harm_knn", True)]
    print(f"[setup] {atlas} · protocolo={protocol} · {len(splits)} folds · seeds={seeds}\n", flush=True)
    print(f"{'arestas':<12} {'harmonizado':>11} {'pooled AUC':>12}")
    print("-" * 38)
    for mode, harm in configs:
        emode = "knn" if mode in ("knn", "harm_knn") else mode
        aucs = []
        for seed in seeds:
            allp, ally = [], []
            for tr, te in splits:
                p, yt = _fold(FC, y, sites, tr, te, emode, seed, device, harm)
                allp.extend(p.tolist()); ally.extend(yt.tolist())
            aucs.append(roc_auc_score(ally, allp))
        print(f"{mode:<12} {str(harm):>11} {np.mean(aucs):>10.3f}±{np.std(aucs):.3f}", flush=True)
    print(f"\nLEITURA ({protocol}): comparar 'site' vs 'harm_knn'. Em random, 'site' deve INFLAR (vazamento); "
          f"em LOSO, 'site' desconecta o teste. 'harm_knn' = site isolado (honesto).")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", choices=list(_ROIS), default="cc200")
    ap.add_argument("--strategy", default="filt_global")
    ap.add_argument("--protocol", choices=["loso", "random"], default="loso")
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    t0 = time.time()
    run(**vars(ap.parse_args()))
    print(f"\n[done] {time.time()-t0:.0f}s", flush=True)
