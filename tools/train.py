"""
LOSO trainer for MOSAIC-v2 (PR-08/09) — writes per-subject predictions to the canonical store.

One fold = hold out one site. Train on the rest with a stratified validation split (early stop
on val AUC — never the test site). Window bags use k_train/k_test sampling (Eq.8). Optional
site-invariance (GRL adversary + CORAL). Per-subject test probabilities go to the PredictionStore
so every model is comparable on identical subjects (paired DeLong / Nadeau-Bengio in PR-03).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from tools.loso import stratified_val_indices, assert_no_site_leakage
from tools.windowed import WindowedABIDE, collate_windows
from tools.metrics import binary_metrics
from tools.store import PredictionStore
from models.mosaic_v2 import MOSAIC
from models.site_invariance import SiteAdversary, coral_penalty

GLOBAL_SITES_FALLBACK = None  # imported lazily from tools.data_loader


def model_tag(mcfg) -> str:
    tag = mcfg.get("name", "mosaic_v2")
    if mcfg.get("adv_site"):
        tag += "+adv"
    if mcfg.get("coral"):
        tag += "+coral"
    if mcfg.get("graph_kind") and mcfg["graph_kind"] != "differentiable":
        tag += f"+{mcfg['graph_kind']}"
    if mcfg.get("roi_aware"):
        tag += "+roi"
    return tag


def _subsample_mask(mask, k, training, gen=None):
    if not k:
        return mask
    out = torch.zeros_like(mask)
    for b in range(mask.size(0)):
        valid = mask[b].nonzero(as_tuple=False).squeeze(-1)
        if valid.numel() <= k:
            out[b, valid] = True
            continue
        if training:
            sel = valid[torch.randperm(valid.numel(), generator=gen)[:k]]
        else:
            sel = valid[torch.linspace(0, valid.numel() - 1, k).round().long().unique()]
        out[b, sel] = True
    return out


@torch.no_grad()
def _evaluate(model, loader, device, k_test, with_ids=False):
    model.eval()
    probs, labels, fids = [], [], []
    for corr, mask, y, _sites, metas in loader:
        corr, mask = corr.to(device), mask.to(device)
        mask = _subsample_mask(mask, k_test, training=False)
        logits, _ = model(corr, mask)
        probs.extend(torch.softmax(logits, 1)[:, 1].cpu().numpy().tolist())
        labels.extend(y.numpy().tolist())
        if with_ids:
            fids.extend([m["file_id"] for m in metas])
    return (probs, labels, fids) if with_ids else (probs, labels)


def train_one_fold(cfg, abide_root, test_site, train_sites, seed, store: PredictionStore,
                   device=None, max_train=None, save_dir=None, verbose=True):
    """Train one LOSO fold; append test predictions to `store`. Returns test AUC.

    If save_dir is given, the best model state is saved there (for PR-12 biomarker analysis).
    verbose=True streams a fold header + per-epoch progress (loss, train/val AUC, kappa/tau)."""
    assert_no_site_leakage(train_sites, test_site)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tcfg, mcfg, dcfg = cfg.train, cfg.model, cfg.data

    full_train = WindowedABIDE(abide_root, list(train_sites),
                               window_len=dcfg.window_len, stride=dcfg.stride)
    test_ds = WindowedABIDE(abide_root, [test_site],
                            window_len=dcfg.window_len, stride=dcfg.stride)

    y_all = np.array(full_train.sample_labels)
    tr_idx, va_idx = stratified_val_indices(y_all, tcfg.val_frac, seed)
    if max_train:  # smoke/dry: truncate
        tr_idx, va_idx = tr_idx[:max_train], va_idx[: max(8, max_train // 4)]
    train_ds, val_ds = Subset(full_train, tr_idx), Subset(full_train, va_idx)

    dl = lambda ds, sh: DataLoader(ds, batch_size=tcfg.batch_size, shuffle=sh,
                                   collate_fn=collate_windows, drop_last=sh)
    train_loader, val_loader, test_loader = dl(train_ds, True), dl(val_ds, False), dl(test_ds, False)

    graph_kwargs = {}
    if mcfg.graph_kind == "sparse":
        graph_kwargs = {"topk": mcfg.get("graph_topk", 20),
                        "learnable_mask": mcfg.get("graph_mask", False),
                        "num_rois": dcfg.num_rois}
    roi_kwargs = {}
    if mcfg.get("roi_aware"):
        from tools.atlas import module_assignment
        ids, _names, nets = module_assignment()
        roi_kwargs = {"roi_aware": True, "module_ids": ids, "num_modules": len(nets)}
    model = MOSAIC(num_rois=dcfg.num_rois, hidden_dim=mcfg.hidden_dim, gat_heads=mcfg.gat_heads,
                   gat_layers=mcfg.gat_layers, temporal_radius=mcfg.temporal_radius,
                   temporal_heads=mcfg.temporal_heads, num_classes=2,
                   graph_kind=mcfg.graph_kind, graph_kwargs=graph_kwargs,
                   dropout=mcfg.dropout, **roi_kwargs).to(device)
    adversary = None
    params = list(model.parameters())
    if mcfg.get("adv_site"):
        from tools.data_loader import GLOBAL_SITES
        adversary = SiteAdversary(2 * mcfg.hidden_dim, len(GLOBAL_SITES)).to(device)
        params += list(adversary.parameters())
    opt = torch.optim.AdamW(params, lr=tcfg.lr, weight_decay=tcfg.weight_decay)
    crit = nn.CrossEntropyLoss(label_smoothing=tcfg.label_smoothing)
    gen = torch.Generator().manual_seed(seed)

    tag = model_tag(mcfg)
    if verbose:
        print(f"\n┌─ {tag} │ LOSO test={test_site} seed={seed} │ "
              f"train {len(train_ds)} (val {len(val_ds)}) over {len(train_sites)} sites │ "
              f"test {len(test_ds)} │ {device} │ graph={mcfg.graph_kind}", flush=True)

    best_val, best_state, patience, epochs_run = -1.0, None, 0, 0
    for epoch in range(tcfg.epochs):
        model.train()
        if adversary:
            adversary.train()
        grl = 2.0 / (1.0 + np.exp(-10.0 * epoch / max(tcfg.epochs - 1, 1))) - 1.0
        tr_probs, tr_labels, loss_sum, nb = [], [], 0.0, 0
        for corr, mask, y, sites, _m in train_loader:
            corr, mask, y, sites = corr.to(device), mask.to(device), y.to(device), sites.to(device)
            mask = _subsample_mask(mask, mcfg.k_train, training=True, gen=gen)
            logits, aux = model(corr, mask)
            loss = crit(logits, y)
            if adversary:
                loss = loss + mcfg.lambda_adv * adversary.loss(aux["z_sub"], sites, grl)
            if mcfg.get("coral"):
                loss = loss + mcfg.lambda_coral * coral_penalty(aux["z_sub"], sites)
            opt.zero_grad(); loss.backward(); opt.step()
            loss_sum += float(loss.item()); nb += 1
            tr_probs.extend(torch.softmax(logits.detach(), 1)[:, 1].cpu().numpy().tolist())
            tr_labels.extend(y.detach().cpu().numpy().tolist())
        epochs_run = epoch + 1

        vp, vy = _evaluate(model, val_loader, device, mcfg.k_test)
        _, _, _, _, va = binary_metrics(vy, vp)
        _, _, _, _, tr_auc = binary_metrics(tr_labels, tr_probs)

        improved = (not np.isnan(va)) and va > best_val
        if improved:
            best_val, patience = va, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1

        if verbose:
            kt = ""
            if hasattr(model.graph, "kappa"):
                kt = f" │ κ {float(model.graph.kappa.detach()):.2f} τ {float(model.graph.tau.detach()):.3f}"
            adv = f" │ grl {grl:.2f}" if adversary else ""
            mark = "★ best" if improved else f"  ({patience}/{tcfg.patience})"
            print(f"   ep {epoch+1:>3}/{tcfg.epochs} │ loss {loss_sum/max(nb,1):.4f} │ "
                  f"train AUC {tr_auc:.3f} │ val AUC {va:.3f} {mark}{kt}{adv}", flush=True)

        if not improved and patience >= tcfg.patience:
            if verbose:
                print(f"   early stop @ epoch {epoch+1} (no val gain for {tcfg.patience} epochs)", flush=True)
            break

    if best_state:
        model.load_state_dict(best_state)
        if save_dir:
            import os
            os.makedirs(save_dir, exist_ok=True)
            torch.save({"state_dict": best_state, "model_cfg": dict(mcfg), "data_cfg": dict(dcfg),
                        "test_site": test_site, "seed": seed},
                       os.path.join(save_dir, f"{tag}_{test_site}_seed{seed}.pt"))
    tp, ty, tfids = _evaluate(model, test_loader, device, mcfg.k_test, with_ids=True)
    _, _, _, _, te_auc = binary_metrics(ty, tp)
    store.append(tag, test_site, seed, tfids, tp, ty)
    if verbose:
        print(f"└─ {tag} {test_site} s{seed}: TEST AUC {te_auc:.4f} "
              f"(best val {best_val:.4f}, {epochs_run} epochs)", flush=True)
    return float(te_auc)
