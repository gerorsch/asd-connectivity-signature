"""BrainGNNPlus — o piso fiel (BrainGNN) + condicionamento demográfico, por flags (Stages 2-4).

Mesma espinha dorsal de braingnn.py (Ra-GConv identity-aware + TopK pooling + readout mean‖max), com:
- use_film=True  → FiLM(idade) condiciona o readout (Stage 2; idade = modulador desenvolvimental).
- adv_specs={nome: n_classes} → cabeças adversárias com GRL sobre a representação penúltima
  (Stage 3; site/FD-bin/eye-status = nuisance de aquisição a remover).

Flags desligadas → idêntico ao piso, então o delta de cada stage é medido limpo no mesmo trainer.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import TopKPooling
from torch_geometric.nn import global_mean_pool as gap, global_max_pool as gmp

from sigma.models.braingnn import MyNNConv
from sigma.models.conditioning import FiLM, AdversaryHead


class BrainGNNPlus(nn.Module):
    def __init__(self, indim: int, R: int, nclass: int = 2, k: int = 8, ratio: float = 0.5,
                 dim1: int = 32, dim2: int = 32, dim3: int = 512, dropout: float = 0.5,
                 use_film: bool = False, adv_specs: dict | None = None):
        super().__init__()
        self.indim, self.R, self.dim1, self.dim2 = indim, R, dim1, dim2
        self.dropout = dropout
        self.n1 = nn.Sequential(nn.Linear(R, k, bias=False), nn.ReLU(), nn.Linear(k, dim1 * indim))
        self.conv1 = MyNNConv(indim, dim1, self.n1)
        self.pool1 = TopKPooling(dim1, ratio=ratio, multiplier=1, nonlinearity=torch.sigmoid)
        self.n2 = nn.Sequential(nn.Linear(R, k, bias=False), nn.ReLU(), nn.Linear(k, dim2 * dim1))
        self.conv2 = MyNNConv(dim1, dim2, self.n2)
        self.pool2 = TopKPooling(dim2, ratio=ratio, multiplier=1, nonlinearity=torch.sigmoid)

        readout_dim = (dim1 + dim2) * 2
        self.use_film = use_film
        if use_film:
            self.film = FiLM(readout_dim, cond_dim=1)               # condiciona o readout na idade
        self.fc1 = nn.Linear(readout_dim, dim2)
        self.bn1 = nn.BatchNorm1d(dim2)
        self.fc2 = nn.Linear(dim2, dim3)
        self.bn2 = nn.BatchNorm1d(dim3)
        self.fc3 = nn.Linear(dim3, nclass)

        self.adv = nn.ModuleDict()
        for name, n in (adv_specs or {}).items():
            self.adv[name] = AdversaryHead(dim3, n)                 # adversário sobre a repr. de 512-d
        self._tag = "braingnn_plus"

    @property
    def tag(self):
        return self._tag

    def forward(self, x, edge_index, batch, edge_attr, pos, age=None, adv_lambd: float = 0.0):
        x = self.conv1(x, edge_index, edge_attr, pos)
        x, edge_index, edge_attr, batch, perm, score1 = self.pool1(x, edge_index, edge_attr.squeeze(), batch)
        pos = pos[perm]
        x1 = torch.cat([gmp(x, batch), gap(x, batch)], dim=1)
        x = self.conv2(x, edge_index, edge_attr, pos)
        x, edge_index, edge_attr, batch, perm, score2 = self.pool2(x, edge_index, edge_attr.squeeze(), batch)
        x2 = torch.cat([gmp(x, batch), gap(x, batch)], dim=1)
        z = torch.cat([x1, x2], dim=1)
        if self.use_film and age is not None:
            z = self.film(z, age.view(-1, 1))                       # γ(idade)·z + β(idade)
        h = F.dropout(F.relu(self.bn1(self.fc1(z))), p=self.dropout, training=self.training)
        rep = F.relu(self.bn2(self.fc2(h)))                          # repr. penúltima (512-d)
        out = F.log_softmax(self.fc3(F.dropout(rep, p=self.dropout, training=self.training)), dim=-1)
        adv_out = {name: head(rep, adv_lambd) for name, head in self.adv.items()}
        return dict(logits=out, s1=torch.sigmoid(score1), s2=torch.sigmoid(score2),
                    rep=rep, adv=adv_out)
