"""GCN transdutivo sobre grafo POPULACIONAL (nós = sujeitos). 2 camadas GCNConv → log_softmax.
Node features = FC reduzida (PCA). Usado p/ isolar o vazamento de site na construção das arestas."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class PopGCN(nn.Module):
    def __init__(self, in_dim, hidden=64, nclass=2, dropout=0.5):
        super().__init__()
        self.c1 = GCNConv(in_dim, hidden)
        self.c2 = GCNConv(hidden, nclass)
        self.dropout = dropout

    def forward(self, x, edge_index, edge_weight=None):
        h = F.relu(self.c1(x, edge_index, edge_weight))
        h = F.dropout(h, p=self.dropout, training=self.training)
        return F.log_softmax(self.c2(h, edge_index, edge_weight), dim=-1)
