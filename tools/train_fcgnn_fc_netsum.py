"""Trainer LOSO para FCGNetFCNetSum — GNN backbone + resumo RSN por sujeito."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from tools.loso import stratified_val_indices, assert_no_site_leakage
from tools.fc_dataset import FCDataset, collate_fc
from tools.metrics import binary_metrics
from tools.store import PredictionStore
from tools.aal_rsn import load_aal116_rsn
from models.fcgnn_fc_netsum import FCGNetFCNetSum


@torch.no_grad()
def _evaluate(model: FCGNetFCNetSum, loader: DataLoader,
              device: torch.device, with_ids: bool = False):
    model.eval()
    probs, labels, fids = [], [], []
    for fc, y, _sites, metas in loader:
        fc = fc.to(device)
        logits = model(fc)
        probs.extend(torch.softmax(logits, 1)[:, 1].cpu().numpy().tolist())
        labels.extend(y.numpy().tolist())
        if with_ids:
            fids.extend([m["file_id"] for m in metas])
    return (probs, labels, fids) if with_ids else (probs, labels)


def train_fcgnn_fc_netsum_fold(cfg, abide_root, test_site, train_sites, seed, store,
                                device=None, max_train=None, verbose=True):
    assert_no_site_leakage(train_sites, test_site)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tcfg, mcfg, dcfg = cfg.train, cfg.model, cfg.data

    full_train = FCDataset(abide_root, list(train_sites))
    test_ds    = FCDataset(abide_root, [test_site])

    y_all = np.array(full_train.sample_labels)
    tr_idx, va_idx = stratified_val_indices(y_all, tcfg.val_frac, seed)
    if max_train:
        tr_idx = tr_idx[:max_train]
        va_idx = va_idx[: max(8, max_train // 4)]

    def make_loader(ds, shuffle):
        return DataLoader(ds, batch_size=tcfg.batch_size, shuffle=shuffle,
                          collate_fn=collate_fc, drop_last=shuffle)

    train_loader = make_loader(Subset(full_train, tr_idx), True)
    val_loader   = make_loader(Subset(full_train, va_idx), False)
    test_loader  = make_loader(test_ds, False)

    rsn_labels = load_aal116_rsn().to(device)

    model = FCGNetFCNetSum(
        rsn_labels=rsn_labels,
        num_rois=dcfg.num_rois,
        d_model=mcfg.d_model,
        spatial_heads=mcfg.spatial_heads,
        spatial_layers=mcfg.spatial_layers,
        dropout=mcfg.dropout,
        edge_dropout=float(mcfg.get("edge_dropout", 0.0)),
        tag_suffix=str(mcfg.get("variant", "netsum")),
    ).to(device)

    opt  = torch.optim.AdamW(model.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay)
    crit = nn.CrossEntropyLoss(label_smoothing=tcfg.label_smoothing)
    tag  = model.tag

    if verbose:
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"\n┌─ {tag} │ LOSO test={test_site} seed={seed} │ "
              f"train {len(tr_idx)} (val {len(va_idx)}) │ test {len(test_ds)} │ "
              f"{device} │ params={n_params:,}", flush=True)

    l1_lambda = float(mcfg.get("l1_lambda", 0.0))
    best_val, best_state, patience, epochs_run = -1.0, None, 0, 0

    for epoch in range(tcfg.epochs):
        model.train()
        tr_probs, tr_labels, loss_sum, nb = [], [], 0.0, 0
        for fc, y, _s, _m in train_loader:
            fc, y = fc.to(device), y.to(device)
            logits = model(fc)
            loss = crit(logits, y)
            if l1_lambda > 0:
                loss = loss + l1_lambda * model.A_logits.abs().mean()
            opt.zero_grad(); loss.backward(); opt.step()
            loss_sum += loss.item(); nb += 1
            tr_probs.extend(torch.softmax(logits.detach(), 1)[:, 1].cpu().numpy().tolist())
            tr_labels.extend(y.detach().cpu().numpy().tolist())

        epochs_run = epoch + 1
        vp, vy = _evaluate(model, val_loader, device)
        _, _, _, _, va = binary_metrics(vy, vp)
        _, _, _, _, tr_auc = binary_metrics(tr_labels, tr_probs)

        improved = (not np.isnan(va)) and va > best_val
        if improved:
            best_val, patience = va, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1

        if verbose:
            mark = "★ best" if improved else f"  ({patience}/{tcfg.patience})"
            print(f"   ep {epoch+1:>3}/{tcfg.epochs} │ loss {loss_sum/max(nb,1):.4f} │ "
                  f"train AUC {tr_auc:.3f} │ val AUC {va:.3f} {mark}", flush=True)

        if not improved and patience >= tcfg.patience:
            if verbose:
                print(f"   early stop @ epoch {epoch+1}", flush=True)
            break

    if best_state:
        model.load_state_dict(best_state)

    # Logar pesos interpretativos do cabeçalho RSN
    if verbose:
        top5 = list(model.rsn_head_weights().items())[:5]
        print(f"   RSN head weights (top-5 |ASD−TC|): "
              + ", ".join(f"{k}={v:+.3f}" for k, v in top5), flush=True)

    tp, ty, tfids = _evaluate(model, test_loader, device, with_ids=True)
    _, _, _, _, te_auc = binary_metrics(ty, tp)
    store.append(tag, test_site, seed, tfids, tp, ty)

    if verbose:
        print(f"└─ {tag} {test_site} s{seed}: TEST AUC {te_auc:.4f} "
              f"(best val {best_val:.4f}, {epochs_run} epochs)", flush=True)
    return float(te_auc)
