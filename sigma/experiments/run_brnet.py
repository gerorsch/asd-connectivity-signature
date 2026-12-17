"""BR-Net sob LOSO — NORMALIZA idade por independência estatística, ancorado em sites age-heterogêneos.

Schedule min-max (Adeli WACV 2021), por batch:
  1. atualiza BP (adversário): minimiza −corr²(idade, idade_pred) sobre a ÂNCORA → BP aprende idade;
  2. atualiza FE+C: L_c (ASD/TD + TPK/GLC) + λ·corr²(idade, idade_pred) sobre a ÂNCORA → FE apaga idade.
ÂNCORA = sujeitos de sites age-heterogêneos (MAX_MUN/NYU/PITT/USM), onde idade varia DENTRO do site →
desacopla idade de site (anti-overcorrection; ver RELATED_WORK §2,§4). Opção --anchor-ctrl restringe
também aos controles (truque de conditional-independence do BR-Net).

Sexo entra no classificador (preservado); idade NÃO entra (é normalizada). Grafo full-connected (k=199).

  python -m sigma.experiments.run_brnet --lam 0     # baseline graph-only (sem normalização)
  python -m sigma.experiments.run_brnet --lam 0.5   # BR-Net
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, roc_auc_score
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from sigma import config
from sigma.eval.loso import loso_splits, stratified_val_indices, assert_no_site_leakage
from sigma.experiments.dynamic_data import build_dynamic, topk_dyn_edges
from sigma.experiments.roiseries import load_roiseries
from sigma.models.braingnn import topk_loss, consist_loss
from sigma.models.brnet import BRNet, corr2

_ROIS = {"cc200": ("rois_cc200", "_rois_cc200.1D"), "cc400": ("rois_cc400", "_rois_cc400.1D")}
HETERO = {"MAX_MUN", "NYU", "PITT", "USM"}            # sites com criança E adulto (âncora)
RATIO, LAMB_TPK, LAMB_GLC = 0.5, 0.1, 0.1


def _make_ds(mean, var, persist, y, node, age_z, sex01, anchor, k):
    R = mean.shape[1]; eye = torch.eye(R, dtype=torch.float32)
    ds = []
    for i in range(mean.shape[0]):
        ei, ea = topk_dyn_edges(mean[i], var[i], persist[i], k=k)
        ds.append(Data(x=torch.from_numpy(node[i]), edge_index=ei, edge_attr=ea, pos=eye.clone(),
                       y=torch.tensor([int(y[i])], dtype=torch.long),
                       age=torch.tensor([float(age_z[i])], dtype=torch.float32),
                       sex=torch.tensor([[float(sex01[i])]], dtype=torch.float32),
                       anchor=torch.tensor([bool(anchor[i])])))
    return ds


@torch.no_grad()
def _eval(model, loader, device):
    model.eval(); ps, ys = [], []
    for b in loader:
        b = b.to(device)
        z, _, _ = model.embed(b.x, b.edge_index, b.batch, b.edge_attr, b.pos)
        ps.extend(torch.exp(model.classify(z, b.sex))[:, 1].cpu().numpy().tolist())
        ys.extend(b.y.cpu().numpy().tolist())
    ps, ys = np.array(ps), np.array(ys)
    return (roc_auc_score(ys, ps) if len(set(ys.tolist())) > 1 else 0.5), ps, ys


def _train_fold(data, mean, var, persist, tr_idx, va_idx, te_idx, R, seed, device, epochs, lr,
                patience, k, lam, anchor_ctrl):
    y, sites = data["y"], data["sites"]
    pool = np.concatenate([tr_idx, va_idx])
    R_ = mean.shape[1]
    mu, sd = mean[pool].reshape(-1, R_).mean(0), mean[pool].reshape(-1, R_).std(0) + 1e-8
    node = ((mean - mu) / sd).astype(np.float32)
    age_mu, age_sd = data["age"][pool].mean(), data["age"][pool].std() + 1e-8
    age_z = (data["age"] - age_mu) / age_sd
    sex01 = (data["sex"] == 2).astype(np.float32)
    is_anchor = np.array([s in HETERO for s in sites])
    if anchor_ctrl:
        is_anchor = is_anchor & (y == 0)                  # só controles (conditional independence)

    def loader(idx, sh, dl=False):
        ds = _make_ds(mean[idx], var[idx], persist[idx], y[idx], node[idx], age_z[idx], sex01[idx],
                      is_anchor[idx], k)
        return DataLoader(ds, batch_size=16, shuffle=sh, drop_last=dl)

    tr_l, va_l, te_l = loader(tr_idx, True, True), loader(va_idx, False), loader(te_idx, False)
    torch.manual_seed(seed)
    model = BRNet(R=R, indim=R, k=8, ratio=RATIO).to(device)
    main_params = list(model.fe.parameters()) + list(model.clf.parameters())
    opt_main = torch.optim.Adam(main_params, lr=lr, weight_decay=5e-3)
    opt_bp = torch.optim.Adam(model.bp.parameters(), lr=lr)

    best_val, best_state, bad, adv_hist = -1.0, None, 0, []
    for _ in range(epochs):
        model.train()
        for b in tr_l:
            b = b.to(device)
            z, s1, s2 = model.embed(b.x, b.edge_index, b.batch, b.edge_attr, b.pos)
            am = b.anchor.view(-1)
            ok = (lam > 0) and (am.sum().item() >= 2) and (b.age[am].std().item() > 1e-3)
            # 1) passo do adversário BP (sobre features congeladas)
            if ok:
                age_pred = model.predict_age(z.detach())
                loss_bp = -corr2(b.age[am], age_pred[am])
                opt_bp.zero_grad(); loss_bp.backward(); opt_bp.step()
            # 2) passo FE+C: classifica + apaga idade
            s1v, s2v = s1.view(b.num_graphs, -1), s2.view(b.num_graphs, -1)
            loss = F.nll_loss(model.classify(z, b.sex), b.y)
            loss = loss + LAMB_TPK * (topk_loss(s1v, RATIO) + topk_loss(s2v, RATIO))
            loss = loss + LAMB_GLC * sum(consist_loss(s1v[b.y == c]) for c in range(2))
            if ok:
                adv = corr2(b.age[am], model.predict_age(z)[am])
                loss = loss + lam * adv
                adv_hist.append(adv.item())
            opt_main.zero_grad(); loss.backward(); opt_main.step()
        va = _eval(model, va_l, device)[0]
        if va > best_val:
            best_val, bad = va, 0
            best_state = {kk: vv.detach().cpu().clone() for kk, vv in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state:
        model.load_state_dict(best_state)
    te_auc, tp, ty = _eval(model, te_l, device)
    return te_auc, tp, ty, best_val, (float(np.mean(adv_hist)) if adv_hist else 0.0)


def run(atlas="cc200", strategy="filt_global", lam=0.5, anchor_ctrl=False, epochs=100, lr=1e-2,
        patience=12, k=199, W=20, frac=0.25, seeds=None, device=None):
    seeds = seeds or config.SEEDS
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    sub, suffix = _ROIS[atlas]
    data = load_roiseries(str(config.DATA_ROOT / "ABIDE_I" / "cpac" / strategy / sub),
                          str(config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv"),
                          suffix, fd_thresh=config.FD_THRESH)
    y, sites = data["y"], data["sites"]
    mean, var, persist = build_dynamic(data["ts"], tag=f"{atlas}_{strategy}", W=W, frac=frac)
    R = mean.shape[1]
    print(f"[setup] {len(y)} sujeitos · full-connected k={k} · λ={lam} · anchor_ctrl={anchor_ctrl} · "
          f"âncora n={int(np.isin(sites, list(HETERO)).sum())}", flush=True)
    splits = loso_splits(sorted(set(sites)))
    per_seed = []
    for seed in seeds:
        config.setup_determinism(seed)
        fold_auc, all_p, all_y, advs = [], [], [], []
        for test_site, train_sites in splits:
            assert_no_site_leakage(train_sites, test_site)
            pool = np.where(np.isin(sites, list(train_sites)))[0]
            te_idx = np.where(sites == test_site)[0]
            tr_rel, va_rel = stratified_val_indices(y[pool], 0.1, seed)
            tr_idx, va_idx = pool[tr_rel], pool[va_rel]
            au, tp, ty, bv, adv = _train_fold(data, mean, var, persist, tr_idx, va_idx, te_idx, R, seed,
                                              device, epochs, lr, patience, k, lam, anchor_ctrl)
            fold_auc.append(au); all_p.extend(tp.tolist()); all_y.extend(ty.tolist()); advs.append(adv)
            print(f"  seed={seed} site={test_site:<12} n={len(te_idx):3d} AUC={au:.3f} (val {bv:.3f} adv_corr²={adv:.3f})",
                  flush=True)
        all_p, all_y = np.array(all_p), np.array(all_y)
        per_seed.append(dict(seed=seed, pooled_auc=roc_auc_score(all_y, all_p),
                             mean_fold_auc=float(np.nanmean(fold_auc)),
                             acc=accuracy_score(all_y, (all_p >= 0.5).astype(int)),
                             adv_corr2=float(np.mean(advs))))
        s = per_seed[-1]
        print(f"[seed {seed}] mean-fold={s['mean_fold_auc']:.3f} pooled={s['pooled_auc']:.3f} "
              f"acc={s['acc']:.3f} adv_corr²={s['adv_corr2']:.3f}", flush=True)
    mf = np.array([s["mean_fold_auc"] for s in per_seed]); pa = np.array([s["pooled_auc"] for s in per_seed])
    ac = np.array([s["acc"] for s in per_seed])
    summary = dict(model="brnet", atlas=atlas, lam=lam, anchor_ctrl=anchor_ctrl, k=k, seeds=list(seeds),
                   per_seed=per_seed, mean_fold_auc_mean=float(mf.mean()), mean_fold_auc_std=float(mf.std()),
                   pooled_auc_mean=float(pa.mean()), pooled_auc_std=float(pa.std()),
                   acc_mean=float(ac.mean()), acc_std=float(ac.std()))
    tag = f"{atlas}_{strategy}_lam{lam}" + ("_ctrl" if anchor_ctrl else "")
    (config.OUTPUTS / f"brnet_{tag}.json").write_text(json.dumps(summary, indent=2))
    print(f"\n=== BR-Net λ={lam} {'(+ctrl)' if anchor_ctrl else ''} LOSO ===")
    print(f"mean-fold AUC = {mf.mean():.3f} ± {mf.std():.3f}  (graph-only/piso ref ~0.63-0.645)")
    print(f"pooled AUC    = {pa.mean():.3f} ± {pa.std():.3f}")
    print(f"accuracy      = {ac.mean():.3f} ± {ac.std():.3f}")
    print(f"[saved] brnet_{tag}.json", flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", choices=list(_ROIS), default="cc200")
    ap.add_argument("--strategy", default="filt_global")
    ap.add_argument("--lam", type=float, default=0.5)
    ap.add_argument("--anchor-ctrl", dest="anchor_ctrl", action="store_true")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--k", type=int, default=199)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    t0 = time.time()
    run(**vars(ap.parse_args()))
    print(f"[done] {time.time() - t0:.0f}s", flush=True)
