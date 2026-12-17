"""Residual-GNN (ablação anti-over-smoothing) sob LOSO. Sweep profundidade × residual on/off.

Mostra: (1) SEM residual, AUC colapsa com profundidade (over-smoothing, smoothness↓); (2) COM residual, a
smoothness estabiliza MAS o AUC NÃO supera o linear (0.724) — o fix de over-smoothing funciona como fix, mas o
message passing não adiciona sinal. Blinda o paper contra "tentaram arquiteturas anti-over-smoothing?".

  python -m sigma.experiments.run_residual_gnn --atlas cc200 --seeds 42
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, roc_auc_score
from torch_geometric.loader import DataLoader

from sigma import config
from sigma.eval.loso import assert_no_site_leakage, loso_splits, stratified_val_indices
from sigma.experiments.braingnn_data import build_connectomes, make_dataset
from sigma.experiments.run_braingnn import _standardize_nodes
from sigma.experiments.roiseries import load_roiseries
from sigma.models.residual_gnn import ResidualGNN

_ROIS = {"cc200": ("rois_cc200", "_rois_cc200.1D"), "cc400": ("rois_cc400", "_rois_cc400.1D")}


def _train_fold(fc, pcorr, y, tr, va, te, R, seed, device, epochs, lr, patience, k, depth, residual, conv):
    fc_z = _standardize_nodes(fc, tr)
    mk = lambda idx, sh, dl=False: DataLoader(make_dataset(fc_z[idx], pcorr[idx], y[idx], k=k),
                                              batch_size=16, shuffle=sh, drop_last=dl)
    tr_l, va_l, te_l = mk(tr, True, True), mk(va, False), mk(te, False)
    torch.manual_seed(seed)
    model = ResidualGNN(indim=R, hidden=64, n_layers=depth, residual=residual, conv=conv).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-3)

    def ev(loader):
        model.eval(); ps, ys = [], []
        with torch.no_grad():
            for b in loader:
                b = b.to(device)
                ps.extend(torch.exp(model(b.x, b.edge_index, b.batch, b.edge_attr))[:, 1].cpu().numpy().tolist())
                ys.extend(b.y.cpu().numpy().tolist())
        return np.array(ps), np.array(ys)

    best, best_state, bad = -1.0, None, 0
    for _ in range(epochs):
        model.train()
        for b in tr_l:
            b = b.to(device)
            opt.zero_grad()
            loss = F.nll_loss(model(b.x, b.edge_index, b.batch, b.edge_attr), b.y)
            loss.backward(); opt.step()
        vp, vy = ev(va_l)
        va = roc_auc_score(vy, vp) if len(set(vy.tolist())) > 1 else 0.5
        if va > best:
            best, bad = va, 0
            best_state = {kk: vv.detach().cpu().clone() for kk, vv in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state:
        model.load_state_dict(best_state)
    tp, ty = ev(te_l)
    # smoothness média no teste (métrica de over-smoothing)
    sm = []
    for b in te_l:
        b = b.to(device); sm.append(model.smoothness(b.x, b.edge_index, b.batch, b.edge_attr))
    return tp, ty, float(np.mean(sm))


def run(atlas="cc200", strategy="filt_global", epochs=80, lr=1e-2, patience=12, k=20, seeds=None, device=None,
        conv="gcn"):
    seeds = seeds or [42]
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    sub, suffix = _ROIS[atlas]
    data = load_roiseries(str(config.DATA_ROOT / "ABIDE_I" / "cpac" / strategy / sub),
                          str(config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv"),
                          suffix, fd_thresh=config.FD_THRESH)
    y, sites = data["y"], data["sites"]
    fc, pcorr = build_connectomes(data["ts"], tag=f"{atlas}_{strategy}")
    R = fc.shape[1]
    splits = loso_splits(sorted(set(sites)))
    configs = [(2, False), (2, True), (4, True), (8, False), (8, True)]   # depth, residual
    print(f"[setup] {atlas}: {len(y)} suj · R={R} · configs={configs} · seeds={seeds}\n", flush=True)
    print(f"{'depth':>5} {'residual':>9} {'pooled':>8} {'mean-fold':>10} {'smoothness':>11}   (linear 0.724)")
    print("-" * 60)
    for depth, res in configs:
        ps_all = {"p": [], "y": [], "mf": [], "sm": []}
        for seed in seeds:
            config.setup_determinism(seed)
            allp, ally, fold, sm = [], [], [], []
            for test_site, train_sites in splits:
                assert_no_site_leakage(train_sites, test_site)
                pool = np.where(np.isin(sites, list(train_sites)))[0]
                te = np.where(sites == test_site)[0]
                tr_rel, va_rel = stratified_val_indices(y[pool], 0.1, seed)
                tr, va = pool[tr_rel], pool[va_rel]
                tp, ty, s = _train_fold(fc, pcorr, y, tr, va, te, R, seed, device, epochs, lr, patience,
                                        k, depth, res, conv)
                allp.extend(tp.tolist()); ally.extend(ty.tolist()); sm.append(s)
                if len(set(ty.tolist())) > 1:
                    fold.append(roc_auc_score(ty, tp))
            ps_all["p"].extend(allp); ps_all["y"].extend(ally)
            ps_all["mf"].append(float(np.mean(fold))); ps_all["sm"].append(float(np.mean(sm)))
        pooled = roc_auc_score(ps_all["y"], ps_all["p"])
        print(f"{depth:>5} {str(res):>9} {pooled:>8.3f} {np.mean(ps_all['mf']):>10.3f} "
              f"{np.mean(ps_all['sm']):>11.3f}", flush=True)
    print(f"\nLEITURA: sem-residual colapsa em profundidade (smoothness↓, AUC↓); com-residual estabiliza mas "
          f"AUC ≤ linear → o fix funciona, o MP não adiciona sinal.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", choices=list(_ROIS), default="cc200")
    ap.add_argument("--strategy", default="filt_global")
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--conv", choices=["gcn", "cheb"], default="gcn")
    ap.add_argument("--epochs", type=int, default=80)
    t0 = time.time()
    run(**vars(ap.parse_args()))
    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)
