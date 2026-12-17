"""Fusão de LOGITS (à la Han) sob LOSO: logreg PURO (fixo por fold) + resíduo de aresta aprendido.

Por fold: (1) StandardScaler+LogisticRegression na FC COMPLETA de treino → lm_logit (log-odds) de todos os
sujeitos (leakage-free, decision_function). (2) EdgeLogitResidual aprende edge_logit; loss = BCEWithLogits(
lm_logit + edge_logit, y), early stop por val-AUC do combinado. Compara logreg-sozinho vs logit-sum.
O head do edge inicia em 0 → começa NO logreg (piso 0.724). Testa: a aresta soma discriminação ao logreg forte?

  python -m sigma.experiments.run_dualpath_logitsum --atlas cc200 --seeds 42
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from sigma import config
from sigma.eval.loso import assert_no_site_leakage, loso_splits, stratified_val_indices
from sigma.experiments.braingnn_data import build_connectomes
from sigma.experiments.roiseries import load_roiseries
from sigma.experiments.run_edgenet import _candidate_edges, _prep_ts
from sigma.models.edge_logit_residual import EdgeLogitResidual

_ROIS = {"cc200": ("rois_cc200", "_rois_cc200.1D"), "cc400": ("rois_cc400", "_rois_cc400.1D")}


def _lm_logits(Xfull, y, tr, C=0.01):
    """logreg PURO ajustado no treino → log-odds de TODOS os sujeitos (leakage-free)."""
    sc = StandardScaler().fit(Xfull[tr])
    clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(sc.transform(Xfull[tr]), y[tr])
    return clf.decision_function(sc.transform(Xfull)).astype(np.float32)   # (S,)


def _loaders(TS, lm, y, tr, va, te, bs=16):
    mk = lambda idx, sh, dl=False: DataLoader(
        TensorDataset(torch.from_numpy(TS[idx]), torch.from_numpy(lm[idx]), torch.tensor(y[idx]).float()),
        batch_size=bs, shuffle=sh, drop_last=dl)
    return mk(tr, True, True), mk(va, False), mk(te, False)


@torch.no_grad()
def _eval(model, loader, device):
    model.eval(); p_sum, p_lm, ys = [], [], []
    for ts, lm, yy in loader:
        ts, lm = ts.to(device), lm.to(device)
        comb = model(ts, lm)
        p_sum.extend(torch.sigmoid(comb).cpu().numpy()); p_lm.extend(torch.sigmoid(lm).cpu().numpy())
        ys.extend(yy.numpy())
    return np.array(p_sum), np.array(p_lm), np.array(ys)


def _train_fold(TS, lm, y, tr, va, te, N, src, dst, seed, device, epochs, lr, patience):
    src, dst = src.to(device), dst.to(device)
    tr_l, va_l, te_l = _loaders(TS, lm, y, tr, va, te)
    torch.manual_seed(seed)
    model = EdgeLogitResidual(N, src, dst, d=32).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    best, best_state, bad = -1.0, None, 0
    for _ in range(epochs):
        model.train()
        for ts, lmb, yy in tr_l:
            ts, lmb, yy = ts.to(device), lmb.to(device), yy.to(device)
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(ts, lmb), yy)
            loss.backward(); opt.step()
        ps, _, yv = _eval(model, va_l, device)
        va_auc = roc_auc_score(yv, ps) if len(set(yv.tolist())) > 1 else 0.5
        if va_auc > best:
            best, bad = va_auc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state:
        model.load_state_dict(best_state)
    return _eval(model, te_l, device)


def run(atlas="cc200", strategy="filt_global", M=2000, L=116, epochs=80, lr=1e-3, patience=12,
        seeds=None, device=None):
    seeds = seeds or [42]
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    sub, suffix = _ROIS[atlas]
    data = load_roiseries(str(config.DATA_ROOT / "ABIDE_I" / "cpac" / strategy / sub),
                          str(config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv"),
                          suffix, fd_thresh=config.FD_THRESH)
    y, sites = data["y"], data["sites"]
    fc, _ = build_connectomes(data["ts"], tag=f"{atlas}_{strategy}")
    N = fc.shape[1]
    iu = np.triu_indices(N, k=1)
    Xfull = np.nan_to_num(fc[:, iu[0], iu[1]])          # FC completa p/ o logreg
    TS = _prep_ts(data["ts"], L=L)
    splits = loso_splits(sorted(set(sites)))
    print(f"[setup] {atlas}: {len(y)} suj · FC={Xfull.shape[1]} · M={M} · seeds={seeds}", flush=True)

    res = {"logreg": [], "logit_sum": []}
    for seed in seeds:
        config.setup_determinism(seed)
        P = {"logreg": [], "logit_sum": []}; Y = []; F_ = {"logreg": [], "logit_sum": []}
        for test_site, train_sites in splits:
            assert_no_site_leakage(train_sites, test_site)
            pool = np.where(np.isin(sites, list(train_sites)))[0]
            te = np.where(sites == test_site)[0]
            tr_rel, va_rel = stratified_val_indices(y[pool], 0.1, seed)
            tr, va = pool[tr_rel], pool[va_rel]
            lm = _lm_logits(Xfull, y, tr)
            src, dst = _candidate_edges(fc, pool, M)
            p_sum, p_lm, yt = _train_fold(TS, lm, y, tr, va, te, N, src, dst, seed, device, epochs, lr, patience)
            Y.extend(yt.tolist())
            P["logreg"].extend(p_lm.tolist()); P["logit_sum"].extend(p_sum.tolist())
            if len(set(yt.tolist())) > 1:
                F_["logreg"].append(roc_auc_score(yt, p_lm)); F_["logit_sum"].append(roc_auc_score(yt, p_sum))
        Y = np.array(Y)
        for k in res:
            res[k].append(dict(pooled=roc_auc_score(Y, np.array(P[k])), mean_fold=float(np.mean(F_[k])),
                               acc=accuracy_score(Y, (np.array(P[k]) >= 0.5).astype(int))))
        print(f"  [seed {seed}] logreg pooled={res['logreg'][-1]['pooled']:.3f} · "
              f"logit_sum pooled={res['logit_sum'][-1]['pooled']:.3f}", flush=True)

    print(f"\n=== fusão de logits (logreg puro + edge residual) · {atlas} LOSO ===")
    print(f"{'modo':<12} {'pooled':>8} {'mean-fold':>10} {'acc':>7}")
    print("-" * 40)
    for k in ("logreg", "logit_sum"):
        pl = np.array([s["pooled"] for s in res[k]]); mf = np.array([s["mean_fold"] for s in res[k]])
        ac = np.array([s["acc"] for s in res[k]])
        sd = f"±{pl.std():.3f}" if len(seeds) > 1 else ""
        print(f"{k:<12} {pl.mean():>8.3f} {mf.mean():>10.3f} {ac.mean():>7.3f} {sd}", flush=True)
    d = res["logit_sum"][0]["pooled"] - res["logreg"][0]["pooled"] if len(seeds) == 1 else \
        np.mean([s["pooled"] for s in res["logit_sum"]]) - np.mean([s["pooled"] for s in res["logreg"]])
    print(f"\nlogit_sum − logreg (pooled) = {d:+.3f}  → CRITÉRIO: >0 = aresta soma ao logreg forte", flush=True)
    (config.OUTPUTS / f"dualpath_logitsum_{atlas}_{strategy}.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", choices=list(_ROIS), default="cc200")
    ap.add_argument("--strategy", default="filt_global")
    ap.add_argument("--M", type=int, default=2000)
    ap.add_argument("--L", type=int, default=116)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    t0 = time.time()
    run(**vars(ap.parse_args()))
    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)
