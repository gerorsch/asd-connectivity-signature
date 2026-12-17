"""PR-09 — Baselines (classes Models) sob LOSO idêntico ao modelo principal.

Provam que o ganho vem do SUBSTRATO (features intra-ROI + scaffold geométrico), não da arquitetura:
- LinearHead     : logreg nas features FORMA, sem grafo.
- FcGnn          : GCNConv sobre grafo ESPARSO de FC por sujeito (o substrato ENVIESADO) — deve cair
                   sob LOSO (importa viés de site pela aresta).
- coords-only    : nó = só posição, sem sinal → CONTROLE, deve dar ~chance (o scaffold não carrega
                   diagnóstico por si).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.nn import GCNConv, global_mean_pool


class FcGnn(nn.Module):
    """GCN sobre grafo de FC por sujeito (substrato enviesado). Node features = perfil FC da ROI."""

    def __init__(self, num_nodes: int, hidden: int = 64, n_layers: int = 2,
                 num_classes: int = 2, dropout: float = 0.5):
        super().__init__()
        self.dropout = dropout
        self.convs = nn.ModuleList()
        c_in = num_nodes
        for _ in range(n_layers):
            self.convs.append(GCNConv(c_in, hidden))
            c_in = hidden
        self.head = nn.Linear(hidden, num_classes)
        self._tag = "fc_gnn"

    @property
    def tag(self) -> str:
        return self._tag

    def forward(self, x: Tensor, edge_index: Tensor, edge_weight: Tensor, batch: Tensor) -> Tensor:
        for conv in self.convs:
            x = F.relu(conv(x, edge_index, edge_weight))
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.head(global_mean_pool(x, batch))


def fc_to_graph(fc: np.ndarray, k: int = 10):
    """FC (N,N) → grafo esparso top-k por |correlação|. (edge_index, edge_weight, node_feats=FC)."""
    N = fc.shape[0]
    a = np.abs(fc).copy()
    np.fill_diagonal(a, -np.inf)
    knn = np.argsort(-a, axis=1)[:, :k]                 # top-k por |corr|
    src = np.repeat(np.arange(N), k)
    dst = knn.reshape(-1)
    # peso NÃO-NEGATIVO (|corr|): GCNConv normaliza por D^{-1/2}; pesos negativos → grau<0 → NaN.
    w = np.abs(fc[src, dst]).astype(np.float32)
    edge_index = torch.tensor(np.stack([src, dst]), dtype=torch.long)
    edge_weight = torch.tensor(w, dtype=torch.float)
    return edge_index, edge_weight, torch.tensor(fc, dtype=torch.float)
