"""PR-07 — GeoScaffoldGNN (classe Models).

GNN que consome o scaffold geométrico via `edge_attr` multidimensional ([gauss(dist), same_yeo])
com a implementação NATIVA do PyG (GINEConv com edge_dim). Arquitetura FIXA entre experimentos.

bold→features (nó) ─GINEConv×L→ global_add_pool ─MLP→ logits
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.nn import GINEConv, BatchNorm, global_add_pool


class GeoScaffoldGNN(nn.Module):
    def __init__(self, in_channels: int, hidden: int = 64, n_layers: int = 3,
                 edge_dim: int = 2, num_classes: int = 2, dropout: float = 0.5):
        super().__init__()
        self.dropout = dropout
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        c_in = in_channels
        for _ in range(n_layers):
            mlp = nn.Sequential(nn.Linear(c_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
            # edge_dim projeta edge_attr (2-D) para a dim de entrada do nó antes da agregação.
            self.convs.append(GINEConv(mlp, edge_dim=edge_dim, train_eps=True))
            self.bns.append(BatchNorm(hidden))
            c_in = hidden
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )
        self._tag = "geoscaffold_gnn"

    @property
    def tag(self) -> str:
        return self._tag

    def forward(self, x: Tensor, edge_index: Tensor, edge_attr: Tensor, batch: Tensor) -> Tensor:
        for conv, bn in zip(self.convs, self.bns):
            x = F.relu(bn(conv(x, edge_index, edge_attr)))
            x = F.dropout(x, p=self.dropout, training=self.training)
        h = global_add_pool(x, batch)
        return self.head(h)
