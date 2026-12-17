"""BrainGNNDemo — desenho do George: BrainGNN → embedding z → [denoise] → concat(age,sex) → MLP.

Conserta as duas falhas do sweep anterior:
- demografia entra por CONCATENAÇÃO (covariável), não FiLM → sem a extrapolação γ(idade) que colapsou
  no LOSO (confound idade×site η²=0.52).
- o denoise de site age no EMBEDDING do grafo (baixa-dim), não na FC crua nem na rep penúltima.

O denoise tem dois sabores comparados (run_braingnn_demo.py):
- ComBat-GAM no z (2 estágios, fora do modelo; preserva age+sex; fecha location/scale entre sites).
- adversário GRL sobre z (fim-a-fim; remove decodabilidade de site).

`backbone()` expõe o readout z (128-d) p/ a extração do ComBat; `head` classifica [z‖demo].
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import TopKPooling
from torch_geometric.nn import global_mean_pool as gap, global_max_pool as gmp

from sigma.models.braingnn import MyNNConv
from sigma.models.conditioning import AdversaryHead


class DemoMLP(nn.Module):
    """Cabeça MLP sobre [embedding ‖ demografia] → log_softmax. Usada fim-a-fim e no 2º estágio do ComBat.

    deep=False → cabeça rasa (in→hidden→2). deep=True → cabeça PROFUNDA igual ao piso BrainGNN
    (in→32→512→2, com BN+dropout), p/ recuperar a discriminação within-site."""

    def __init__(self, embed_dim: int, n_demo: int, nclass: int = 2, hidden: int = 64,
                 dropout: float = 0.5, deep: bool = False):
        super().__init__()
        self.dropout = dropout
        self.deep = deep
        din = embed_dim + n_demo
        if deep:
            self.fc1 = nn.Linear(din, 32); self.bn1 = nn.BatchNorm1d(32)
            self.fc2 = nn.Linear(32, 512); self.bn2 = nn.BatchNorm1d(512)
            self.fc3 = nn.Linear(512, nclass)
        else:
            self.fc1 = nn.Linear(din, hidden); self.bn1 = nn.BatchNorm1d(hidden)
            self.fc2 = nn.Linear(hidden, nclass)

    def forward(self, z, demo):
        h = torch.cat([z, demo], dim=1) if demo is not None else z
        h = F.dropout(F.relu(self.bn1(self.fc1(h))), p=self.dropout, training=self.training)
        if self.deep:
            h = F.dropout(F.relu(self.bn2(self.fc2(h))), p=self.dropout, training=self.training)
            return F.log_softmax(self.fc3(h), dim=-1)
        return F.log_softmax(self.fc2(h), dim=-1)


class BrainGNNDemo(nn.Module):
    def __init__(self, indim: int, R: int, n_demo: int = 2, nclass: int = 2, k: int = 8,
                 ratio: float = 0.5, dim1: int = 32, dim2: int = 32, head_hidden: int = 64,
                 dropout: float = 0.5, adv_sites: int = 0, deep_head: bool = False):
        super().__init__()
        self.indim, self.R = indim, R
        self.n1 = nn.Sequential(nn.Linear(R, k, bias=False), nn.ReLU(), nn.Linear(k, dim1 * indim))
        self.conv1 = MyNNConv(indim, dim1, self.n1)
        self.pool1 = TopKPooling(dim1, ratio=ratio, multiplier=1, nonlinearity=torch.sigmoid)
        self.n2 = nn.Sequential(nn.Linear(R, k, bias=False), nn.ReLU(), nn.Linear(k, dim2 * dim1))
        self.conv2 = MyNNConv(dim1, dim2, self.n2)
        self.pool2 = TopKPooling(dim2, ratio=ratio, multiplier=1, nonlinearity=torch.sigmoid)
        self.embed_dim = (dim1 + dim2) * 2
        self.head = DemoMLP(self.embed_dim, n_demo, nclass, head_hidden, dropout, deep=deep_head)
        self.adv = AdversaryHead(self.embed_dim, adv_sites) if adv_sites > 0 else None
        self._tag = "braingnn_demo"

    @property
    def tag(self):
        return self._tag

    def backbone(self, x, edge_index, batch, edge_attr, pos):
        """Espinha BrainGNN → embedding do grafo z (readout mean‖max) + scores de pooling."""
        x = self.conv1(x, edge_index, edge_attr, pos)
        x, edge_index, edge_attr, batch, perm, score1 = self.pool1(x, edge_index, edge_attr.squeeze(), batch)
        pos = pos[perm]
        x1 = torch.cat([gmp(x, batch), gap(x, batch)], dim=1)
        x = self.conv2(x, edge_index, edge_attr, pos)
        x, edge_index, edge_attr, batch, perm, score2 = self.pool2(x, edge_index, edge_attr.squeeze(), batch)
        x2 = torch.cat([gmp(x, batch), gap(x, batch)], dim=1)
        z = torch.cat([x1, x2], dim=1)
        return z, torch.sigmoid(score1), torch.sigmoid(score2)

    def forward(self, x, edge_index, batch, edge_attr, pos, demo=None, adv_lambd: float = 0.0):
        z, s1, s2 = self.backbone(x, edge_index, batch, edge_attr, pos)
        logits = self.head(z, demo)
        adv_out = self.adv(z, adv_lambd) if self.adv is not None else None
        return dict(logits=logits, z=z, s1=s1, s2=s2, adv=adv_out)
