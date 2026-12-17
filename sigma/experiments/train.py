"""PR-08 — Treino + LOSO leakage-free (TrainTools).

Loop LOSO (reuso do splitter do MOSAIC); z-score das features de nó ajustado SÓ no treino do fold e
aplicado ao teste (leakage-free, substitui ComBat como passo primário); early stopping por validação
interna estratificada; logits por sujeito no store comum (formato MOSAIC).
"""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch_geometric.loader import DataLoader

from sigma.data.dataset import GeoDatasetTools
from sigma.eval.loso import loso_splits, stratified_val_indices, assert_no_site_leakage
from sigma.models.gine import GeoScaffoldGNN


def default_model_factory(in_channels: int) -> torch.nn.Module:
    return GeoScaffoldGNN(in_channels=in_channels, hidden=64, n_layers=3, dropout=0.5)


class TrainTools:
    def __init__(self, epochs: int = 50, lr: float = 1e-3, weight_decay: float = 1e-4,
                 batch_size: int = 16, patience: int = 10, val_frac: float = 0.1,
                 device: str | None = None):
        self.epochs = epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.patience = patience
        self.val_frac = val_frac
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    # ── z-score leakage-free das features de nó (colunas [:F]) ───────────────
    @staticmethod
    def standardize(feats: np.ndarray, train_idx: Sequence[int]) -> np.ndarray:
        """Ajusta média/desvio nas amostras de TREINO e aplica a todas. feats (S,N,F)."""
        S, N, F = feats.shape
        tr = feats[np.asarray(train_idx)].reshape(-1, F)
        mu, sd = tr.mean(0), tr.std(0) + 1e-8
        return ((feats - mu) / sd).astype(np.float32)

    def _loaders(self, feats, scaffold, y, sites, tr_idx, va_idx, te_idx):
        b = GeoDatasetTools()
        sub = lambda idx: b.build(feats[idx], scaffold, np.asarray(y)[idx],
                                  np.asarray(sites)[idx])
        mk = lambda ds, sh: DataLoader(ds, batch_size=self.batch_size, shuffle=sh)
        return (mk(sub(tr_idx), True), mk(sub(va_idx), False), mk(sub(te_idx), False))

    @torch.no_grad()
    def _eval(self, model, loader):
        model.eval()
        probs, labels = [], []
        for b in loader:
            b = b.to(self.device)
            logit = model(b.x, b.edge_index, b.edge_attr, b.batch)
            probs.extend(torch.softmax(logit, 1)[:, 1].cpu().numpy().tolist())
            labels.extend(b.y.cpu().numpy().tolist())
        return np.array(probs), np.array(labels)

    def run_fold(self, feats, scaffold, y, sites, train_sites, test_site, seed, store,
                 model_factory: Callable = default_model_factory, model_tag: str = "geoscaffold",
                 verbose: bool = False) -> float:
        assert_no_site_leakage(train_sites, test_site)
        sites = np.asarray(sites)
        y = np.asarray(y)
        train_pool = np.where(np.isin(sites, list(train_sites)))[0]
        te_idx = np.where(sites == test_site)[0]

        # z-score ajustado SÓ no pool de treino (inclui val interno; nunca o teste)
        feats_z = self.standardize(feats, train_pool)

        tr_rel, va_rel = stratified_val_indices(y[train_pool], self.val_frac, seed)
        tr_idx, va_idx = train_pool[tr_rel], train_pool[va_rel]

        tr_loader, va_loader, te_loader = self._loaders(
            feats_z, scaffold, y, sites, tr_idx, va_idx, te_idx)

        torch.manual_seed(seed)
        model = model_factory(feats.shape[2] + 3).to(self.device)
        opt = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        crit = torch.nn.CrossEntropyLoss()

        best_val, best_state, patience = -1.0, None, 0
        for _ in range(self.epochs):
            model.train()
            for b in tr_loader:
                b = b.to(self.device)
                opt.zero_grad()
                loss = crit(model(b.x, b.edge_index, b.edge_attr, b.batch), b.y)
                loss.backward(); opt.step()
            vp, vy = self._eval(model, va_loader)
            va = roc_auc_score(vy, vp) if len(set(vy.tolist())) > 1 else 0.5
            if va > best_val:
                best_val, patience = va, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                patience += 1
                if patience >= self.patience:
                    break
        if best_state:
            model.load_state_dict(best_state)

        tp, ty = self._eval(model, te_loader)
        fids = [f"{test_site}_{i}" for i in te_idx]
        store.append(model_tag, test_site, seed, fids, tp.tolist(), ty.tolist())
        auc = roc_auc_score(ty, tp) if len(set(ty.tolist())) > 1 else float("nan")
        if verbose:
            print(f"[{model_tag}] test={test_site} seed={seed} AUC={auc:.3f} (val {best_val:.3f})")
        return float(auc)

    def run_loso(self, feats, scaffold, y, sites, seed, store, **kw) -> list[float]:
        aucs = []
        for test_site, train_sites in loso_splits(sorted(set(sites))):
            aucs.append(self.run_fold(feats, scaffold, y, sites, train_sites,
                                      test_site, seed, store, **kw))
        return aucs
