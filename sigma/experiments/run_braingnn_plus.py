"""Stages 2-4 — LOSO do BrainGNNPlus: piso + FiLM(idade) + adversário (site/FD/eye-status).

Mede o DELTA de cada peça demográfica sobre o piso fiel, no MESMO protocolo LOSO indutivo leakage-free.
Encodings são por-fold (idade z-scored no treino; site→índice só dos sites de treino; FD em tercis do
treino; eye-status 0/1/2). Adversário com ramp de λ (schedule DANN) — invariância cresce ao longo do treino.

  --stage base  → idêntico ao piso (sanidade)
  --stage film  → + FiLM(idade)
  --stage adv   → + adversário (site+FD+eye)
  --stage full  → FiLM + adversário

Reporta AUC pooled, AUC mean-fold, ACC e — p/ o adversário — a SITE-AUC residual (invariância).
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
from sigma.experiments.braingnn_data import build_connectomes, topk_edges
from sigma.experiments.roiseries import load_roiseries
from sigma.models.braingnn import topk_loss, consist_loss
from sigma.models.braingnn_plus import BrainGNNPlus

_ROIS = {"cc400": ("rois_cc400", "_rois_cc400.1D"), "cc200": ("rois_cc200", "_rois_cc200.1D")}
RATIO, LAMB_TPK, LAMB_GLC, LAMB_ADV = 0.5, 0.1, 0.1, 0.3


def _make_ds(fc, pcorr, y, age=None, site=None, eye=None, fdbin=None, k=20):
    R = fc.shape[1]
    eye_mat = torch.eye(R, dtype=torch.float32)
    ds = []
    for i in range(fc.shape[0]):
        ei, ea = topk_edges(pcorr[i], k=k)
        d = Data(x=torch.from_numpy(fc[i]), edge_index=ei, edge_attr=ea, pos=eye_mat.clone(),
                 y=torch.tensor([int(y[i])], dtype=torch.long))
        if age is not None:
            d.age = torch.tensor([float(age[i])], dtype=torch.float32)
        if site is not None:
            d.site = torch.tensor([int(site[i])], dtype=torch.long)
        if eye is not None:
            d.eye = torch.tensor([int(eye[i])], dtype=torch.long)
        if fdbin is not None:
            d.fdbin = torch.tensor([int(fdbin[i])], dtype=torch.long)
        ds.append(d)
    return ds


def _fold_encodings(data, train_pool, idx, age_mu, age_sd, site_map, fd_edges):
    """Encodings por-fold (idade z-scored, site→índice de treino, FD em tercis, eye 0/1/2)."""
    age = (data["age"][idx] - age_mu) / age_sd
    site = np.array([site_map.get(s, 0) for s in data["sites"][idx]])     # site não-visto → 0 (ignorado no teste)
    eye = data["eye"][idx].copy()
    fdbin = np.digitize(data["fd"][idx], fd_edges)                        # 0/1/2 tercis
    return age, site, eye, fdbin


def _train_fold(data, fc, pcorr, tr_idx, va_idx, te_idx, R, seed, device, epochs, lr, patience, k,
                stage):
    y = data["y"]
    train_pool = np.concatenate([tr_idx, va_idx])
    # z-score node features (leakage-free)
    tr_flat = fc[train_pool].reshape(-1, R)
    mu, sd = tr_flat.mean(0), tr_flat.std(0) + 1e-8
    fc_z = ((fc - mu) / sd).astype(np.float32)
    # encodings demográficos por-fold
    age_mu, age_sd = data["age"][train_pool].mean(), data["age"][train_pool].std() + 1e-8
    train_sites = sorted(set(data["sites"][train_pool]))
    site_map = {s: i for i, s in enumerate(train_sites)}
    fd_edges = np.quantile(data["fd"][train_pool], [1 / 3, 2 / 3])
    use_film = stage in ("film", "full")
    use_adv = stage in ("adv", "full")
    adv_specs = {"site": len(train_sites), "eye": 3, "fdbin": 3} if use_adv else {}

    def ds_for(idx, shuffle, drop_last=False):
        age, site, eye, fdbin = _fold_encodings(data, train_pool, idx, age_mu, age_sd, site_map, fd_edges)
        ds = _make_ds(fc_z[idx], pcorr[idx], y[idx], age=age, site=site, eye=eye, fdbin=fdbin, k=k)
        return DataLoader(ds, batch_size=16, shuffle=shuffle, drop_last=drop_last)

    tr_loader = ds_for(tr_idx, True, True)
    va_loader = ds_for(va_idx, False)
    te_loader = ds_for(te_idx, False)

    torch.manual_seed(seed)
    model = BrainGNNPlus(indim=R, R=R, nclass=2, ratio=RATIO, use_film=use_film,
                         adv_specs=adv_specs).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-3)

    @torch.no_grad()
    def run_eval(loader):
        model.eval()
        ps, ys, st, sp = [], [], [], []
        for b in loader:
            b = b.to(device)
            o = model(b.x, b.edge_index, b.batch, b.edge_attr, b.pos,
                      age=getattr(b, "age", None))
            ps.extend(torch.exp(o["logits"])[:, 1].cpu().numpy().tolist())
            ys.extend(b.y.cpu().numpy().tolist())
            if use_adv:                                       # prob p/ site-AUC residual (invariância)
                sp.extend(torch.softmax(o["adv"]["site"], 1).cpu().numpy().tolist())
                st.extend(b.site.cpu().numpy().tolist())
        return np.array(ps), np.array(ys), st, sp

    best_val, best_state, bad = -1.0, None, 0
    for ep in range(epochs):
        lambd = LAMB_ADV * (2.0 / (1.0 + np.exp(-10 * ep / epochs)) - 1.0)   # ramp DANN 0→LAMB_ADV
        model.train()
        for b in tr_loader:
            b = b.to(device)
            opt.zero_grad()
            o = model(b.x, b.edge_index, b.batch, b.edge_attr, b.pos,
                      age=getattr(b, "age", None), adv_lambd=lambd)
            s1 = o["s1"].view(b.num_graphs, -1)
            s2 = o["s2"].view(b.num_graphs, -1)
            loss = F.nll_loss(o["logits"], b.y)
            loss = loss + LAMB_TPK * (topk_loss(s1, RATIO) + topk_loss(s2, RATIO))
            loss = loss + LAMB_GLC * sum(consist_loss(s1[b.y == c]) for c in range(2))
            if use_adv:
                loss = loss + F.cross_entropy(o["adv"]["site"], b.site)
                loss = loss + F.cross_entropy(o["adv"]["eye"], b.eye)
                loss = loss + F.cross_entropy(o["adv"]["fdbin"], b.fdbin)
            loss.backward(); opt.step()
        vp, vy, _, _ = run_eval(va_loader)
        va = roc_auc_score(vy, vp) if len(set(vy.tolist())) > 1 else 0.5
        if va > best_val:
            best_val, bad = va, 0
            best_state = {kk: vv.detach().cpu().clone() for kk, vv in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state:
        model.load_state_dict(best_state)
    tp, ty, _, _ = run_eval(te_loader)
    return tp, ty, best_val


def run(atlas="cc200", strategy="filt_global", stage="full", epochs=100, lr=1e-2, patience=12,
        k=20, seeds=None, device=None):
    seeds = seeds or config.SEEDS
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    sub, suffix = _ROIS[atlas]
    rois_dir = str(config.DATA_ROOT / "ABIDE_I" / "cpac" / strategy / sub)
    pheno = str(config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv")
    print(f"[load] {atlas}/{strategy} stage={stage} …", flush=True)
    data = load_roiseries(rois_dir, pheno, suffix, fd_thresh=config.FD_THRESH)
    y, sites = data["y"], data["sites"]
    print(f"[load] {len(y)} sujeitos · {len(set(sites))} sites · ASD={y.mean():.2%}", flush=True)
    tag = f"{atlas}_{strategy}"
    fc, pcorr = build_connectomes(data["ts"], tag=tag)
    R = fc.shape[1]
    print(f"[connectome] R={R} pronto", flush=True)

    splits = loso_splits(sorted(set(sites)))
    per_seed = []
    for seed in seeds:
        config.setup_determinism(seed)
        fold_auc, all_p, all_y = [], [], []
        for test_site, train_sites in splits:
            assert_no_site_leakage(train_sites, test_site)
            train_pool = np.where(np.isin(sites, list(train_sites)))[0]
            te_idx = np.where(sites == test_site)[0]
            tr_rel, va_rel = stratified_val_indices(y[train_pool], 0.1, seed)
            tr_idx, va_idx = train_pool[tr_rel], train_pool[va_rel]
            tp, ty, bv = _train_fold(data, fc, pcorr, tr_idx, va_idx, te_idx, R, seed,
                                     device, epochs, lr, patience, k, stage)
            auc = roc_auc_score(ty, tp) if len(set(ty.tolist())) > 1 else float("nan")
            fold_auc.append(auc); all_p.extend(tp.tolist()); all_y.extend(ty.tolist())
            print(f"  seed={seed} site={test_site:<12} n={len(te_idx):3d} AUC={auc:.3f} (val {bv:.3f})",
                  flush=True)
        all_p, all_y = np.array(all_p), np.array(all_y)
        pooled = roc_auc_score(all_y, all_p)
        acc = accuracy_score(all_y, (all_p >= 0.5).astype(int))
        mf = float(np.nanmean(fold_auc))
        per_seed.append(dict(seed=seed, pooled_auc=pooled, mean_fold_auc=mf, acc=acc))
        print(f"[seed {seed}] pooled={pooled:.3f} mean-fold={mf:.3f} ACC={acc:.3f}", flush=True)

    aucs = np.array([s["pooled_auc"] for s in per_seed])
    mfs = np.array([s["mean_fold_auc"] for s in per_seed])
    accs = np.array([s["acc"] for s in per_seed])
    summary = dict(model=f"braingnn_plus_{stage}", atlas=atlas, strategy=strategy, stage=stage,
                   n=int(len(y)), seeds=list(seeds), epochs=epochs, lr=lr, k=k, per_seed=per_seed,
                   pooled_auc_mean=float(aucs.mean()), pooled_auc_std=float(aucs.std()),
                   mean_fold_auc_mean=float(mfs.mean()), mean_fold_auc_std=float(mfs.std()),
                   acc_mean=float(accs.mean()), acc_std=float(accs.std()))
    out_path = config.OUTPUTS / f"braingnn_plus_{stage}_{tag}_loso.json"
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\n=== BrainGNNPlus[{stage}] LOSO {tag} ===")
    print(f"pooled AUC   = {aucs.mean():.3f} ± {aucs.std():.3f}")
    print(f"mean-fold AUC= {mfs.mean():.3f} ± {mfs.std():.3f}")
    print(f"accuracy     = {accs.mean():.3f} ± {accs.std():.3f}")
    print(f"[saved] {out_path}", flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", choices=list(_ROIS), default="cc200")
    ap.add_argument("--strategy", default="filt_global",
                    choices=["filt_global", "filt_noglobal", "nofilt_global", "nofilt_noglobal"])
    ap.add_argument("--stage", choices=["base", "film", "adv", "full"], default="full")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    t0 = time.time()
    run(**{k: v for k, v in vars(ap.parse_args()).items()})
    print(f"[done] {time.time() - t0:.0f}s", flush=True)
