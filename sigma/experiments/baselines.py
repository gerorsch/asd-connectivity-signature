"""PR-09 — Runners dos baselines sob LOSO idêntico (populam o store comum para stats vs SIGMA)."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from sigma.eval.loso import loso_splits
from sigma.models.baselines import FcGnn, fc_to_graph
from sigma.experiments.train import TrainTools


class LinearBaselineTools:
    """Logreg leakage-free sob LOSO nas features achatadas (ex.: FORMA vencedora)."""

    def __init__(self, C: float = 1.0):
        self.C = C

    def run_loso(self, X: np.ndarray, y, sites, seed, store, model_tag="linear_shape"):
        X = X.reshape(X.shape[0], -1)
        y = np.asarray(y); sites = np.asarray(sites)
        aucs = []
        for test_site, train_sites in loso_splits(sorted(set(sites))):
            tr = np.isin(sites, list(train_sites)); te = sites == test_site
            sc = StandardScaler().fit(X[tr])
            clf = LogisticRegression(max_iter=2000, C=self.C, class_weight="balanced")
            clf.fit(sc.transform(X[tr]), y[tr])
            p = clf.predict_proba(sc.transform(X[te]))[:, 1]
            fids = [f"{test_site}_{i}" for i in np.where(te)[0]]
            store.append(model_tag, test_site, seed, fids, p.tolist(), y[te].tolist())
            aucs.append(roc_auc_score(y[te], p) if len(set(y[te])) > 1 else float("nan"))
        return aucs


class FcGnnTools:
    """GCN sobre grafo de FC por sujeito (substrato enviesado) sob LOSO."""

    def __init__(self, k: int = 10, epochs: int = 30, lr: float = 1e-3,
                 batch_size: int = 16, device: str | None = None):
        self.k = k; self.epochs = epochs; self.lr = lr; self.batch_size = batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def _data_list(self, fc_mats, y, idx):
        out = []
        for i in idx:
            ei, ew, x = fc_to_graph(fc_mats[i], k=self.k)
            out.append(Data(x=x, edge_index=ei, edge_weight=ew,
                            y=torch.tensor([int(y[i])])))
        return out

    @torch.no_grad()
    def _eval(self, model, loader):
        model.eval(); ps, ys = [], []
        for b in loader:
            b = b.to(self.device)
            logit = model(b.x, b.edge_index, b.edge_weight, b.batch)
            ps.extend(torch.softmax(logit, 1)[:, 1].cpu().numpy().tolist())
            ys.extend(b.y.cpu().numpy().tolist())
        return np.array(ps), np.array(ys)

    def run_loso(self, fc_mats, y, sites, seed, store, model_tag="fc_gnn"):
        y = np.asarray(y); sites = np.asarray(sites); N = fc_mats.shape[1]
        aucs = []
        for test_site, train_sites in loso_splits(sorted(set(sites))):
            tr = np.where(np.isin(sites, list(train_sites)))[0]
            te = np.where(sites == test_site)[0]
            torch.manual_seed(seed)
            model = FcGnn(num_nodes=N, hidden=32, n_layers=2).to(self.device)
            opt = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=1e-4)
            crit = torch.nn.CrossEntropyLoss()
            loader = DataLoader(self._data_list(fc_mats, y, tr), batch_size=self.batch_size, shuffle=True)
            for _ in range(self.epochs):
                model.train()
                for b in loader:
                    b = b.to(self.device); opt.zero_grad()
                    crit(model(b.x, b.edge_index, b.edge_weight, b.batch), b.y).backward(); opt.step()
            te_loader = DataLoader(self._data_list(fc_mats, y, te), batch_size=self.batch_size)
            p, yy = self._eval(model, te_loader)
            fids = [f"{test_site}_{i}" for i in te]
            store.append(model_tag, test_site, seed, fids, p.tolist(), yy.tolist())
            aucs.append(roc_auc_score(yy, p) if len(set(yy.tolist())) > 1 else float("nan"))
        return aucs


def run_coords_only_loso(scaffold, y, sites, seed, store, model_tag="coords_only",
                         epochs=20, device="cpu"):
    """CONTROLE: nó sem sinal (feature constante) + scaffold. Deve dar ~chance."""
    N = scaffold.pos.shape[0]
    S = len(y)
    dummy = np.zeros((S, N, 1), dtype=np.float32)   # sinal nulo
    tt = TrainTools(epochs=epochs, batch_size=16, patience=epochs, device=device)
    return tt.run_loso(dummy, scaffold, y, sites, seed, store, model_tag=model_tag)
