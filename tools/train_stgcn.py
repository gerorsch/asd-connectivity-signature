"""
Trainer LOSO para SpatioTemporalGCN — usa RawBOLDDataset (sinal BOLD bruto).

Segue a mesma estrutura de train_probe.py: LOSO, validação estratificada, early stop
em val AUC, predições no PredictionStore para comparação via DeLong/Nadeau-Bengio.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from tools.loso import stratified_val_indices, assert_no_site_leakage
from tools.raw_bold import RawBOLDDataset, collate_raw
from tools.metrics import binary_metrics
from tools.store import PredictionStore
from models.stgcn import SpatioTemporalGCN


@torch.no_grad()
def _evaluate_stgcn(model: SpatioTemporalGCN, loader: DataLoader,
                    device: torch.device, with_ids: bool = False):
    model.eval()
    probs, labels, fids = [], [], []
    for bold, time_mask, y, _sites, metas in loader:
        bold, time_mask = bold.to(device), time_mask.to(device)
        logits = model(bold, time_mask)
        probs.extend(torch.softmax(logits, 1)[:, 1].cpu().numpy().tolist())
        labels.extend(y.numpy().tolist())
        if with_ids:
            fids.extend([m["file_id"] for m in metas])
    return (probs, labels, fids) if with_ids else (probs, labels)


def train_stgcn_fold(
    cfg,
    abide_root: str,
    test_site: str,
    train_sites,
    seed: int,
    store: PredictionStore,
    device=None,
    max_train: int | None = None,
    verbose: bool = True,
    return_stats: bool = False,
):
    """Treina uma fold LOSO do SpatioTemporalGCN; grava predições no store.

    Returns:
        AUC no site de teste (float).
    """
    assert_no_site_leakage(train_sites, test_site)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tcfg, mcfg, dcfg = cfg.train, cfg.model, cfg.data

    full_train = RawBOLDDataset(abide_root, list(train_sites))
    test_ds = RawBOLDDataset(abide_root, [test_site])

    y_all = np.array(full_train.sample_labels)
    tr_idx, va_idx = stratified_val_indices(y_all, tcfg.val_frac, seed)
    if max_train:
        tr_idx = tr_idx[:max_train]
        va_idx = va_idx[: max(8, max_train // 4)]

    train_ds = Subset(full_train, tr_idx)
    val_ds = Subset(full_train, va_idx)

    def make_loader(ds, shuffle):
        return DataLoader(ds, batch_size=tcfg.batch_size, shuffle=shuffle,
                          collate_fn=collate_raw, drop_last=shuffle)

    train_loader = make_loader(train_ds, shuffle=True)
    val_loader = make_loader(val_ds, shuffle=False)
    test_loader = make_loader(test_ds, shuffle=False)

    # Prior de distância (PR-06): inicializa A_logits com decaimento small-world por distância
    # entre ROIs, mantendo-o aprendível. Off por padrão (dist_logit_init=None → init uniforme).
    dist_logit_init = None
    if bool(getattr(mcfg, "dist_prior", False)):
        import torch as _torch
        from tools.atlas_coords import load_dist, decay_logit_init
        sigma = float(getattr(mcfg, "dist_sigma", 20.0))
        dist = load_dist(dcfg.atlas)
        if dist.shape[0] != dcfg.num_rois:
            raise ValueError(f"dist {dist.shape} incompatível com num_rois={dcfg.num_rois} "
                             f"(atlas={dcfg.atlas})")
        dist_logit_init = _torch.from_numpy(decay_logit_init(dist, sigma))
        if verbose:
            print(f"   [dist_prior] atlas={dcfg.atlas} sigma={sigma}mm "
                  f"-> A_logits init por decaimento de distância", flush=True)

    model = SpatioTemporalGCN(
        num_rois=dcfg.num_rois,
        temporal_stride=mcfg.temporal_stride,
        d_model=mcfg.d_model,
        spatial_heads=mcfg.spatial_heads,
        spatial_layers=mcfg.spatial_layers,
        temporal_heads=mcfg.temporal_heads,
        temporal_layers=mcfg.temporal_layers,
        dropout=mcfg.dropout,
        dist_logit_init=dist_logit_init,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay)
    crit = nn.CrossEntropyLoss(label_smoothing=tcfg.label_smoothing)
    # Regularização opcional: L1 sobre o grafo denso aprendível A_logits (392² no CC400 é
    # a maior fonte de overfit). Empurra a adjacência para esparsa/neutra. l1_lambda=0 → off.
    l1_lambda = float(getattr(mcfg, "l1_lambda", 0.0) or 0.0)
    tag = model.tag

    if verbose:
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(
            f"\n┌─ {tag} │ LOSO test={test_site} seed={seed} │ "
            f"train {len(train_ds)} (val {len(val_ds)}) over {len(list(train_sites))} sites │ "
            f"test {len(test_ds)} │ {device} │ params={n_params:,}",
            flush=True,
        )

    best_val, best_state, patience, epochs_run = -1.0, None, 0, 0
    best_train = -1.0  # melhor train AUC alcançado (diagnóstico de underfit)

    for epoch in range(tcfg.epochs):
        model.train()
        tr_probs, tr_labels, loss_sum, nb = [], [], 0.0, 0

        for bold, time_mask, y, _sites, _metas in train_loader:
            bold = bold.to(device)
            time_mask = time_mask.to(device)
            y = y.to(device)

            logits = model(bold, time_mask)
            loss = crit(logits, y)
            if l1_lambda > 0.0:
                loss = loss + l1_lambda * model.A_logits.abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

            loss_sum += float(loss.item())
            nb += 1
            tr_probs.extend(torch.softmax(logits.detach(), 1)[:, 1].cpu().numpy().tolist())
            tr_labels.extend(y.detach().cpu().numpy().tolist())

        epochs_run = epoch + 1
        vp, vy = _evaluate_stgcn(model, val_loader, device)
        _, _, _, _, va = binary_metrics(vy, vp)
        _, _, _, _, tr_auc = binary_metrics(tr_labels, tr_probs)
        if not np.isnan(tr_auc):
            best_train = max(best_train, tr_auc)

        improved = (not np.isnan(va)) and va > best_val
        if improved:
            best_val, patience = va, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience += 1

        if verbose:
            mark = "★ best" if improved else f"  ({patience}/{tcfg.patience})"
            print(
                f"   ep {epoch+1:>3}/{tcfg.epochs} │ loss {loss_sum/max(nb,1):.4f} │ "
                f"train AUC {tr_auc:.3f} │ val AUC {va:.3f} {mark}",
                flush=True,
            )

        if not improved and patience >= tcfg.patience:
            if verbose:
                print(f"   early stop @ epoch {epoch+1}", flush=True)
            break

    if best_state:
        model.load_state_dict(best_state)

    tp, ty, tfids = _evaluate_stgcn(model, test_loader, device, with_ids=True)
    _, _, _, _, te_auc = binary_metrics(ty, tp)
    store.append(tag, test_site, seed, tfids, tp, ty)

    if verbose:
        print(
            f"└─ {tag} {test_site} s{seed}: TEST AUC {te_auc:.4f} "
            f"(best val {best_val:.4f}, {epochs_run} epochs)",
            flush=True,
        )
    if return_stats:
        return {"test_auc": float(te_auc), "best_val": float(best_val),
                "best_train": float(best_train), "epochs": int(epochs_run)}
    return float(te_auc)
