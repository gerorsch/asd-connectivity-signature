"""Stage 1 — LOSO indutivo do BrainGNN fiel (o PISO identity-aware).

Pipeline por fold (leakage-free):
  1. z-score das features de nó (perfil Pearson) ajustado SÓ no pool de treino;
  2. dataset indutivo (1 grafo/sujeito) → DataLoader em batches de sujeitos (evita OOM transdutivo);
  3. treina BrainGNN com loss combinada = NLL + 0.1·TPK(s1,s2) + 0.1·GLC(s1) (receita do repo);
  4. early stopping por AUC de validação interna estratificada;
  5. mede AUC e ACURÁCIA no site held-out.

Multi-seed (config.SEEDS). Agrega AUC pooled, ACC, e média±dp entre seeds. Salva JSON p/ revisão.

Uso:
  python -m sigma.experiments.run_braingnn --atlas cc200 --strategy filt_global --epochs 100
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, roc_auc_score
from torch_geometric.loader import DataLoader

from sigma import config
from sigma.eval.loso import loso_splits, stratified_val_indices, assert_no_site_leakage
from sigma.experiments.braingnn_data import build_connectomes, make_dataset
from sigma.experiments.roiseries import load_roiseries
from sigma.models.braingnn import BrainGNN, topk_loss, consist_loss

_ROIS = {"cc400": ("rois_cc400", "_rois_cc400.1D"), "cc200": ("rois_cc200", "_rois_cc200.1D")}
RATIO = 0.5
LAMB_TPK = 0.1
LAMB_GLC = 0.1


def _standardize_nodes(fc: np.ndarray, train_idx: np.ndarray) -> np.ndarray:
    """z-score por coluna do perfil de FC, média/dp ajustados SÓ no treino. fc (S,R,R)."""
    S, R, _ = fc.shape
    tr = fc[train_idx].reshape(-1, R)
    mu, sd = tr.mean(0), tr.std(0) + 1e-8
    return ((fc - mu) / sd).astype(np.float32)


def _train_fold(fc, pcorr, y, tr_idx, va_idx, te_idx, R, seed, device, epochs, lr, patience, k):
    fc_z = _standardize_nodes(fc, tr_idx)               # leakage-free
    mk = lambda idx, sh, dl=False: DataLoader(make_dataset(fc_z[idx], pcorr[idx], y[idx], k=k),
                                              batch_size=16, shuffle=sh, drop_last=dl)
    # drop_last no treino: evita batch de tamanho 1 que quebra a BatchNorm
    tr_loader, va_loader, te_loader = mk(tr_idx, True, True), mk(va_idx, False), mk(te_idx, False)

    torch.manual_seed(seed)
    model = BrainGNN(indim=R, R=R, nclass=2, ratio=RATIO).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-3)

    def run_eval(loader):
        model.eval()
        ps, ys = [], []
        with torch.no_grad():
            for b in loader:
                b = b.to(device)
                out = model(b.x, b.edge_index, b.batch, b.edge_attr, b.pos)[0]
                ps.extend(torch.exp(out)[:, 1].cpu().numpy().tolist())   # log_softmax → prob
                ys.extend(b.y.cpu().numpy().tolist())
        return np.array(ps), np.array(ys)

    best_val, best_state, bad = -1.0, None, 0
    for _ in range(epochs):
        model.train()
        for b in tr_loader:
            b = b.to(device)
            opt.zero_grad()
            out, _, _, s1, s2 = model(b.x, b.edge_index, b.batch, b.edge_attr, b.pos)
            s1 = s1.view(b.num_graphs, -1)
            s2 = s2.view(b.num_graphs, -1)
            loss = torch.nn.functional.nll_loss(out, b.y)
            loss = loss + LAMB_TPK * (topk_loss(s1, RATIO) + topk_loss(s2, RATIO))
            loss = loss + LAMB_GLC * sum(consist_loss(s1[b.y == c]) for c in range(2))
            loss.backward(); opt.step()
        vp, vy = run_eval(va_loader)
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
    tp, ty = run_eval(te_loader)
    return tp, ty, best_val


def run(atlas="cc200", strategy="filt_global", epochs=100, lr=1e-2, patience=12, k=20,
        seeds=None, device=None):
    seeds = seeds or config.SEEDS
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    sub, suffix = _ROIS[atlas]
    rois_dir = str(config.DATA_ROOT / "ABIDE_I" / "cpac" / strategy / sub)
    pheno = str(config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv")

    print(f"[load] {atlas}/{strategy} …", flush=True)
    data = load_roiseries(rois_dir, pheno, suffix, fd_thresh=config.FD_THRESH)
    y, sites = data["y"], data["sites"]
    print(f"[load] {len(y)} sujeitos · {len(set(sites))} sites · ASD={y.mean():.2%}", flush=True)

    tag = f"{atlas}_{strategy}"
    print(f"[connectome] Pearson + partial corr (cache braingnn_{tag}) …", flush=True)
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
            tp, ty, bv = _train_fold(fc, pcorr, y, tr_idx, va_idx, te_idx, R, seed,
                                     device, epochs, lr, patience, k)
            auc = roc_auc_score(ty, tp) if len(set(ty.tolist())) > 1 else float("nan")
            fold_auc.append(auc); all_p.extend(tp.tolist()); all_y.extend(ty.tolist())
            print(f"  seed={seed} site={test_site:<12} n={len(te_idx):3d} AUC={auc:.3f} (val {bv:.3f})",
                  flush=True)
        all_p, all_y = np.array(all_p), np.array(all_y)
        pooled_auc = roc_auc_score(all_y, all_p)
        acc = accuracy_score(all_y, (all_p >= 0.5).astype(int))
        mean_fold = float(np.nanmean(fold_auc))
        per_seed.append(dict(seed=seed, pooled_auc=pooled_auc, mean_fold_auc=mean_fold, acc=acc))
        print(f"[seed {seed}] pooled AUC={pooled_auc:.3f} · mean-fold AUC={mean_fold:.3f} · ACC={acc:.3f}",
              flush=True)

    aucs = np.array([s["pooled_auc"] for s in per_seed])
    accs = np.array([s["acc"] for s in per_seed])
    summary = dict(model="braingnn", atlas=atlas, strategy=strategy, n=int(len(y)),
                   n_sites=int(len(set(sites))), seeds=list(seeds), epochs=epochs, lr=lr, k=k,
                   per_seed=per_seed,
                   pooled_auc_mean=float(aucs.mean()), pooled_auc_std=float(aucs.std()),
                   acc_mean=float(accs.mean()), acc_std=float(accs.std()))
    out_path = config.OUTPUTS / f"braingnn_{tag}_loso.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\n=== BrainGNN LOSO {tag} ===")
    print(f"pooled AUC = {aucs.mean():.3f} ± {aucs.std():.3f}")
    print(f"accuracy   = {accs.mean():.3f} ± {accs.std():.3f}")
    print(f"[saved] {out_path}", flush=True)
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", choices=list(_ROIS), default="cc200")
    ap.add_argument("--strategy", default="filt_global",
                    choices=["filt_global", "filt_noglobal", "nofilt_global", "nofilt_noglobal"])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    t0 = time.time()
    run(**{k: v for k, v in vars(ap.parse_args()).items()})
    print(f"[done] {time.time() - t0:.0f}s", flush=True)
