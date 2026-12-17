"""
Trainer LOSO para STGCNClassifier (STConv OFICIAL do PyG Temporal).

Usa RawBOLDDataset (BOLD bruto). Grafo de grupo FIXO (kNN por distância entre ROIs) construído
uma vez e compartilhado no batch. Séries truncadas/padded a seq_len fixo (STConv exige T uniforme
no batch). Mesma disciplina LOSO + val estratificada + early-stop em val AUC + store dos demais.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from tools.loso import stratified_val_indices, assert_no_site_leakage
from tools.raw_bold import RawBOLDDataset
from tools.metrics import binary_metrics
from tools.store import PredictionStore
from tools.atlas_coords import load_dist, knn_graph_from_dist
from models.stgcn_pyg import STGCNClassifier


def _make_collate(seq_len: int):
    """Collate: BOLD (N,T) -> X (B, seq_len, N, 1), truncando/padding no tempo."""
    def collate(batch):
        xs, ys, fids = [], [], []
        for bold, label, _site, meta in batch:
            N, T = bold.shape
            if T >= seq_len:
                b = bold[:, :seq_len]
            else:
                b = torch.cat([bold, torch.zeros(N, seq_len - T)], dim=1)
            xs.append(b.T.unsqueeze(-1))            # (seq_len, N, 1)
            ys.append(int(label))
            fids.append(meta["file_id"])
        return torch.stack(xs), torch.tensor(ys, dtype=torch.long), fids
    return collate


@torch.no_grad()
def _evaluate(model, loader, edge_index, edge_weight, device, with_ids=False):
    model.eval()
    probs, labels, fids = [], [], []
    for X, y, batch_fids in loader:
        logits = model(X.to(device), edge_index, edge_weight)
        probs.extend(torch.softmax(logits, 1)[:, 1].cpu().numpy().tolist())
        labels.extend(y.numpy().tolist())
        if with_ids:
            fids.extend(batch_fids)
    return (probs, labels, fids) if with_ids else (probs, labels)


def train_stgcn_pyg_fold(cfg, abide_root, test_site, train_sites, seed, store,
                         device=None, verbose=True, return_stats=False):
    assert_no_site_leakage(train_sites, test_site)
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tcfg, mcfg, dcfg = cfg.train, cfg.model, cfg.data
    seq_len = int(getattr(mcfg, "seq_len", 116))

    # Grafo de grupo FIXO: kNN por distância entre ROIs (compartilhado por todos os sujeitos).
    dist = load_dist(dcfg.atlas)
    if dist.shape[0] != dcfg.num_rois:
        raise ValueError(f"dist {dist.shape} != num_rois {dcfg.num_rois} (atlas={dcfg.atlas})")
    ei_np, ew_np = knn_graph_from_dist(dist, k=int(mcfg.knn_k), sigma=float(mcfg.knn_sigma))
    edge_index = torch.from_numpy(ei_np).to(device)
    edge_weight = torch.from_numpy(ew_np).to(device)

    full_train = RawBOLDDataset(abide_root, list(train_sites))
    test_ds = RawBOLDDataset(abide_root, [test_site])
    y_all = np.array(full_train.sample_labels)
    tr_idx, va_idx = stratified_val_indices(y_all, tcfg.val_frac, seed)

    collate = _make_collate(seq_len)

    def loader(ds, shuffle):
        return DataLoader(ds, batch_size=tcfg.batch_size, shuffle=shuffle,
                          collate_fn=collate, drop_last=shuffle)

    train_loader = loader(Subset(full_train, tr_idx), True)
    val_loader = loader(Subset(full_train, va_idx), False)
    test_loader = loader(test_ds, False)

    model = STGCNClassifier(
        num_nodes=dcfg.num_rois, in_channels=1,
        hidden_channels=mcfg.hidden_channels, out_channels=mcfg.out_channels,
        kernel_size=mcfg.kernel_size, K=mcfg.K, n_blocks=mcfg.n_blocks,
        dropout=mcfg.dropout,
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg.lr, weight_decay=tcfg.weight_decay)
    crit = nn.CrossEntropyLoss(label_smoothing=tcfg.label_smoothing)
    tag = model.tag

    if verbose:
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"\n┌─ {tag} │ test={test_site} seed={seed} │ train {len(tr_idx)} (val {len(va_idx)}) │ "
              f"test {len(test_ds)} │ kNN k={mcfg.knn_k} E={ei_np.shape[1]} │ seq={seq_len} │ "
              f"{device} │ params={n_params:,}", flush=True)

    best_val, best_state, patience, epochs_run, best_train = -1.0, None, 0, 0, -1.0
    for epoch in range(tcfg.epochs):
        model.train()
        tr_probs, tr_labels, loss_sum, nb = [], [], 0.0, 0
        for X, y, _ in train_loader:
            X, y = X.to(device), y.to(device)
            logits = model(X, edge_index, edge_weight)
            loss = crit(logits, y)
            opt.zero_grad(); loss.backward(); opt.step()
            loss_sum += float(loss.item()); nb += 1
            tr_probs.extend(torch.softmax(logits.detach(), 1)[:, 1].cpu().numpy().tolist())
            tr_labels.extend(y.detach().cpu().numpy().tolist())

        epochs_run = epoch + 1
        vp, vy = _evaluate(model, val_loader, edge_index, edge_weight, device)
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
            print(f"   ep {epoch+1:>3}/{tcfg.epochs} │ loss {loss_sum/max(nb,1):.4f} │ "
                  f"train AUC {tr_auc:.3f} │ val AUC {va:.3f} {mark}", flush=True)
        if not improved and patience >= tcfg.patience:
            if verbose:
                print(f"   early stop @ epoch {epoch+1}", flush=True)
            break

    if best_state:
        model.load_state_dict(best_state)
    tp, ty, tfids = _evaluate(model, test_loader, edge_index, edge_weight, device, with_ids=True)
    _, _, _, _, te_auc = binary_metrics(ty, tp)
    store.append(tag, test_site, seed, tfids, tp, ty)
    if verbose:
        print(f"└─ {tag} {test_site} s{seed}: TEST AUC {te_auc:.4f} "
              f"(best val {best_val:.4f}, {epochs_run} epochs)", flush=True)

    if return_stats:
        return {"test_auc": float(te_auc), "best_val": float(best_val),
                "best_train": float(best_train), "epochs": int(epochs_run)}
    return float(te_auc)
