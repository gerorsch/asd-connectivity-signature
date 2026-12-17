"""EdgeTemporalNet sob LOSO (Modelo 2 = sem MP; Modelo 3 = --mp-layers>0). Compara com o linear (0.741).

Por fold: candidato = top-M arestas da FC-MÉDIA de TREINO (vocabulário fixo p/ o gate de grupo, leakage-free).
Séries z-scored por ROI (→ co-flutuação média = Pearson), truncadas/padded a L. q_ij(t) computado na GPU.
Loss = NLL + λ·esparsidade(gate). Sexo entra na cabeça (idade NÃO — double-bind). Early stopping por val AUC.

  python -m sigma.experiments.run_edgenet --mp-layers 0   # Modelo 2 (EdgeTemporalNet)
  python -m sigma.experiments.run_edgenet --mp-layers 2   # Modelo 3 (Edge-LineGNN)
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from sigma import config
from sigma.eval.loso import loso_splits, stratified_val_indices, assert_no_site_leakage
from sigma.experiments.braingnn_data import build_connectomes
from sigma.experiments.roiseries import load_roiseries
from sigma.models.edge_temporal import EdgeTemporalNet

_ROIS = {"cc200": ("rois_cc200", "_rois_cc200.1D"), "cc400": ("rois_cc400", "_rois_cc400.1D")}


def _prep_ts(ts_list, L=116):
    """z-score por ROI (→ co-flut média = Pearson) + trunca/padda a L. Retorna (S, N, L)."""
    N = ts_list[0].shape[1]
    out = np.zeros((len(ts_list), N, L), dtype=np.float32)
    for k, ts in enumerate(ts_list):
        z = (ts - ts.mean(0)) / (ts.std(0) + 1e-8)           # (T,N)
        z = z.T                                              # (N,T)
        T = z.shape[1]
        out[k, :, :min(T, L)] = z[:, :L]
    return out


def _candidate_edges(fc, train_idx, M):
    """top-M arestas por |FC-média de treino| (triângulo superior). Retorna (src, dst) long tensors."""
    mean_fc = np.abs(fc[train_idx].mean(0))
    iu = np.triu_indices(mean_fc.shape[0], k=1)
    vals = mean_fc[iu]
    sel = np.argsort(-vals)[:M]
    return torch.tensor(iu[0][sel], dtype=torch.long), torch.tensor(iu[1][sel], dtype=torch.long)


def _loaders(TS, y, sex, tr, va, te, bs=16):
    mk = lambda idx, sh, dl=False: DataLoader(
        TensorDataset(torch.from_numpy(TS[idx]), torch.tensor(y[idx]),
                      torch.from_numpy(sex[idx][:, None].astype(np.float32))),
        batch_size=bs, shuffle=sh, drop_last=dl)
    return mk(tr, True, True), mk(va, False), mk(te, False)


@torch.no_grad()
def _eval(model, loader, device):
    model.eval(); ps, ys = [], []
    for ts, yy, sx in loader:
        out = model(ts.to(device), sx.to(device))[0]
        ps.extend(torch.exp(out)[:, 1].cpu().numpy()); ys.extend(yy.numpy())
    ps, ys = np.array(ps), np.array(ys)
    return (roc_auc_score(ys, ps) if len(set(ys.tolist())) > 1 else 0.5), ps, ys


def _train_fold(TS, fc, y, sex, tr, va, te, N, src, dst, seed, device, epochs, lr, patience,
                mp_layers, lam_sparse, readout):
    src, dst = src.to(device), dst.to(device)
    tr_l, va_l, te_l = _loaders(TS, y, sex, tr, va, te)
    torch.manual_seed(seed)
    model = EdgeTemporalNet(N, src, dst, d=32, n_demo=1, mp_layers=mp_layers, readout=readout).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    best, best_state, bad = -1.0, None, 0
    for _ in range(epochs):
        model.train()
        for ts, yy, sx in tr_l:
            ts, yy, sx = ts.to(device), yy.to(device), sx.to(device)
            opt.zero_grad()
            out, g = model(ts, sx)
            loss = F.nll_loss(out, yy) + lam_sparse * g.mean()
            loss.backward(); opt.step()
        va_auc = _eval(model, va_l, device)[0]
        if va_auc > best:
            best, bad = va_auc, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state:
        model.load_state_dict(best_state)
    au, tp, ty = _eval(model, te_l, device)
    return au, tp, ty, best, model                       # model (best) exposto p/ extrair embedding


def run(atlas="cc200", strategy="filt_global", mp_layers=0, M=2000, L=116, lam_sparse=1e-3,
        epochs=80, lr=1e-3, patience=12, seeds=None, device=None, readout="edge"):
    seeds = seeds or config.SEEDS
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    sub, suffix = _ROIS[atlas]
    data = load_roiseries(str(config.DATA_ROOT / "ABIDE_I" / "cpac" / strategy / sub),
                          str(config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv"),
                          suffix, fd_thresh=config.FD_THRESH)
    y, sites = data["y"], data["sites"]
    sex = (data["sex"] == 2).astype(np.float32)
    fc, _ = build_connectomes(data["ts"], tag=f"{atlas}_{strategy}")
    N = fc.shape[1]
    TS = _prep_ts(data["ts"], L=L)
    name = "edgenet" + (f"_mp{mp_layers}" if mp_layers else "")
    print(f"[setup] {atlas}: {len(y)} sujeitos · N={N} · M={M} arestas · L={L} · mp_layers={mp_layers}", flush=True)

    splits = loso_splits(sorted(set(sites)))
    per_seed = []
    for seed in seeds:
        config.setup_determinism(seed)
        fold_auc, allp, ally = [], [], []
        for test_site, train_sites in splits:
            assert_no_site_leakage(train_sites, test_site)
            pool = np.where(np.isin(sites, list(train_sites)))[0]
            te = np.where(sites == test_site)[0]
            tr_rel, va_rel = stratified_val_indices(y[pool], 0.1, seed)
            tr, va = pool[tr_rel], pool[va_rel]
            src, dst = _candidate_edges(fc, pool, M)
            au, tp, ty, bv, _ = _train_fold(TS, fc, y, sex, tr, va, te, N, src, dst, seed, device,
                                            epochs, lr, patience, mp_layers, lam_sparse, readout)
            fold_auc.append(au); allp.extend(tp.tolist()); ally.extend(ty.tolist())
            print(f"  seed={seed} site={test_site:<12} n={len(te):3d} AUC={au:.3f} (val {bv:.3f})", flush=True)
        allp, ally = np.array(allp), np.array(ally)
        per_seed.append(dict(seed=seed, pooled_auc=roc_auc_score(ally, allp),
                             mean_fold_auc=float(np.nanmean(fold_auc)),
                             acc=accuracy_score(ally, (allp >= 0.5).astype(int))))
        s = per_seed[-1]
        print(f"[seed {seed}] mean-fold={s['mean_fold_auc']:.3f} pooled={s['pooled_auc']:.3f} acc={s['acc']:.3f}",
              flush=True)
    mf = np.array([s["mean_fold_auc"] for s in per_seed]); pa = np.array([s["pooled_auc"] for s in per_seed])
    ac = np.array([s["acc"] for s in per_seed])
    summary = dict(model=name, atlas=atlas, mp_layers=mp_layers, M=M, L=L, lam_sparse=lam_sparse,
                   readout=readout, seeds=list(seeds), per_seed=per_seed,
                   mean_fold_auc_mean=float(mf.mean()), mean_fold_auc_std=float(mf.std()),
                   pooled_auc_mean=float(pa.mean()), pooled_auc_std=float(pa.std()),
                   acc_mean=float(ac.mean()), acc_std=float(ac.std()))
    (config.OUTPUTS / f"{name}_{atlas}_{strategy}.json").write_text(json.dumps(summary, indent=2))
    print(f"\n=== {name} LOSO {atlas} ===")
    print(f"mean-fold AUC = {mf.mean():.3f} ± {mf.std():.3f}  (linear Pearson: cc200 0.709 / cc400 0.737)")
    print(f"pooled AUC    = {pa.mean():.3f} ± {pa.std():.3f}  (linear: cc200 0.724 / cc400 0.741)")
    print(f"accuracy      = {ac.mean():.3f} ± {ac.std():.3f}")
    print(f"[saved] {name}_{atlas}_{strategy}.json", flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", choices=list(_ROIS), default="cc200")
    ap.add_argument("--strategy", default="filt_global")
    ap.add_argument("--mp-layers", dest="mp_layers", type=int, default=0)
    ap.add_argument("--M", type=int, default=2000)
    ap.add_argument("--L", type=int, default=116)
    ap.add_argument("--lam-sparse", dest="lam_sparse", type=float, default=1e-3)
    ap.add_argument("--readout", choices=["edge", "mean"], default="edge")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    t0 = time.time()
    run(**vars(ap.parse_args()))
    print(f"[done] {time.time()-t0:.0f}s", flush=True)
