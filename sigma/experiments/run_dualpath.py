"""Edge-native dual-pathway sob LOSO. Compara pathway LINEAR (FC) sozinho vs DUAL (FC + edge aprendido).

Por fold: candidato = top-M arestas da FC-média de treino (leakage-free). fc_vec = Pearson dessas arestas por
sujeito (pathway linear). BOLD z-scored (pathway edge). Warmup (Han pretrain): congela o pathway edge nas
primeiras `warmup` épocas p/ o linear assentar antes da fusão. Teste: dual > linear?

  python -m sigma.experiments.run_dualpath --seeds 42            # roda linear E dual, compara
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
from sigma.eval.loso import assert_no_site_leakage, loso_splits, stratified_val_indices
from sigma.experiments.braingnn_data import build_connectomes
from sigma.experiments.roiseries import load_roiseries
from sigma.experiments.run_edgenet import _candidate_edges, _prep_ts
from sigma.models.dual_pathway_edge import DualPathwayEdge

_ROIS = {"cc200": ("rois_cc200", "_rois_cc200.1D"), "cc400": ("rois_cc400", "_rois_cc400.1D")}


def _loaders(TS, FCV, y, sex, tr, va, te, bs=16):
    mk = lambda idx, sh, dl=False: DataLoader(
        TensorDataset(torch.from_numpy(TS[idx]), torch.from_numpy(FCV[idx]), torch.tensor(y[idx]),
                      torch.from_numpy(sex[idx][:, None].astype(np.float32))),
        batch_size=bs, shuffle=sh, drop_last=dl)
    return mk(tr, True, True), mk(va, False), mk(te, False)


@torch.no_grad()
def _eval(model, loader, device, edge_off):
    model.eval(); ps, ys = [], []
    for ts, fcv, yy, sx in loader:
        out = model(ts.to(device), fcv.to(device), sx.to(device), edge_off=edge_off)
        ps.extend(torch.exp(out)[:, 1].cpu().numpy()); ys.extend(yy.numpy())
    ps, ys = np.array(ps), np.array(ys)
    return (roc_auc_score(ys, ps) if len(set(ys.tolist())) > 1 else 0.5), ps, ys


def _train_fold(TS, FCV, y, sex, tr, va, te, N, src, dst, seed, device, epochs, lr, patience,
                edge_off, warmup):
    src, dst = src.to(device), dst.to(device)
    tr_l, va_l, te_l = _loaders(TS, FCV, y, sex, tr, va, te)
    torch.manual_seed(seed)
    model = DualPathwayEdge(N, src, dst, d=32, n_demo=1).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    edge_params = (list(model.enc.parameters()) + [model.alpha] + list(model.gate.parameters())
                   + list(model.proj.parameters()) + list(model.edge_emb.parameters()))
    best, best_state, bad = -1.0, None, 0
    for ep in range(epochs):
        froze = (not edge_off) and (ep < warmup)              # warmup: pathway edge congelado
        for p in edge_params:
            p.requires_grad_(not froze)
        eoff = edge_off or froze                              # durante warmup roda como linear
        model.train()
        for ts, fcv, yy, sx in tr_l:
            ts, fcv, yy, sx = ts.to(device), fcv.to(device), yy.to(device), sx.to(device)
            opt.zero_grad()
            loss = F.nll_loss(model(ts, fcv, sx, edge_off=eoff), yy)
            loss.backward(); opt.step()
        va = _eval(model, va_l, device, edge_off)[0]
        if va > best:
            best, bad = va, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state:
        model.load_state_dict(best_state)
    au, tp, ty = _eval(model, te_l, device, edge_off)
    return au, tp, ty, best


def run(atlas="cc200", strategy="filt_global", M=2000, L=116, epochs=80, lr=1e-3, patience=12,
        warmup=15, seeds=None, device=None):
    seeds = seeds or [42]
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
    splits = loso_splits(sorted(set(sites)))
    print(f"[setup] {atlas}: {len(y)} suj · N={N} M={M} · warmup={warmup} · seeds={seeds}", flush=True)

    res = {}
    for mode in ("linear", "dual"):
        edge_off = (mode == "linear")
        per_seed = []
        for seed in seeds:
            config.setup_determinism(seed)
            allp, ally, foldauc = [], [], []
            for test_site, train_sites in splits:
                assert_no_site_leakage(train_sites, test_site)
                pool = np.where(np.isin(sites, list(train_sites)))[0]
                te = np.where(sites == test_site)[0]
                tr_rel, va_rel = stratified_val_indices(y[pool], 0.1, seed)
                tr, va = pool[tr_rel], pool[va_rel]
                src, dst = _candidate_edges(fc, pool, M)
                FCV = np.nan_to_num(fc[:, src.numpy(), dst.numpy()]).astype(np.float32)   # Pearson das arestas
                au, tp, ty, _ = _train_fold(TS, FCV, y, sex, tr, va, te, N, src, dst, seed, device,
                                            epochs, lr, patience, edge_off, warmup)
                allp.extend(tp.tolist()); ally.extend(ty.tolist())
                if len(set(ty.tolist())) > 1:
                    foldauc.append(au)
            allp, ally = np.array(allp), np.array(ally)
            per_seed.append(dict(pooled=roc_auc_score(ally, allp), mean_fold=float(np.mean(foldauc)),
                                 acc=accuracy_score(ally, (allp >= 0.5).astype(int))))
            print(f"  [{mode} seed {seed}] pooled={per_seed[-1]['pooled']:.3f} "
                  f"mean-fold={per_seed[-1]['mean_fold']:.3f}", flush=True)
        pl = np.array([s["pooled"] for s in per_seed]); mf = np.array([s["mean_fold"] for s in per_seed])
        ac = np.array([s["acc"] for s in per_seed])
        res[mode] = dict(pooled=float(pl.mean()), pooled_std=float(pl.std()), mean_fold=float(mf.mean()),
                         acc=float(ac.mean()), per_seed=per_seed)

    print(f"\n=== edge-native dual-pathway · {atlas} LOSO ===")
    print(f"{'modo':<10} {'pooled':>8} {'mean-fold':>10} {'acc':>7}")
    print("-" * 38)
    for mode in ("linear", "dual"):
        r = res[mode]
        sd = f"±{r['pooled_std']:.3f}" if len(seeds) > 1 else ""
        print(f"{mode:<10} {r['pooled']:>8.3f} {r['mean_fold']:>10.3f} {r['acc']:>7.3f} {sd}", flush=True)
    d = res["dual"]["pooled"] - res["linear"]["pooled"]
    print(f"\ndual − linear (pooled) = {d:+.3f}  → CRITÉRIO: >0 = pathway aprendido soma ao linear", flush=True)
    (config.OUTPUTS / f"dualpath_{atlas}_{strategy}.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", choices=list(_ROIS), default="cc200")
    ap.add_argument("--strategy", default="filt_global")
    ap.add_argument("--M", type=int, default=2000)
    ap.add_argument("--L", type=int, default=116)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--warmup", type=int, default=15)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    t0 = time.time()
    run(**vars(ap.parse_args()))
    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)
