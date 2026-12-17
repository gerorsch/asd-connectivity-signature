"""BrainGNN fiel (Li et al. 2021, MedIA) — o PISO identity-aware que funciona.

Receita verificada do código oficial (xxlya/BrainGNN_Pytorch):
- nó = perfil de FC (linha da matriz de Pearson), dim = #ROIs.
- aresta = |partial correlation| por sujeito.
- Ra-GConv (MyNNConv): pesos de convolução ESPECÍFICOS por ROI, gerados do one-hot da ROI via MLP com
  K=8 bases de comunidade → NÃO permutation-invariant (respeita identidade da ROI).
- R-pool: TopKPooling (ratio 0.5, gate sigmoid), 2 blocos conv→pool, seleciona ROIs salientes.
- readout = mean‖max por bloco, concatenado. head MLP → log_softmax.
- losses extras: TopK pooling (separa scores selecionados/não) + group-level consistency.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import TopKPooling
from torch_geometric.nn import global_mean_pool as gap, global_max_pool as gmp
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.utils import add_remaining_self_loops, softmax

EPS = 1e-10


class MyNNConv(MessagePassing):
    """Ra-GConv: W_i (peso por ROI) = reshape(MLP(one-hot da ROI i)); x_i ← W_iᵀ x_i; propaga com
    edge_weight normalizado por softmax sobre vizinhos; agrega por média + bias."""

    def __init__(self, in_channels: int, out_channels: int, nn_module: nn.Module, aggr: str = "mean"):
        super().__init__(aggr=aggr)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.nn = nn_module
        self.bias = nn.Parameter(torch.zeros(out_channels))

    def forward(self, x, edge_index, edge_weight, pseudo):
        ew = edge_weight.squeeze() if edge_weight is not None else None
        edge_index, ew = add_remaining_self_loops(edge_index, ew, fill_value=1.0, num_nodes=x.size(0))
        weight = self.nn(pseudo).view(-1, self.in_channels, self.out_channels)   # (N, in, out)
        x = torch.matmul(x.unsqueeze(1), weight).squeeze(1)                       # W_iᵀ x_i
        return self.propagate(edge_index, x=x, edge_weight=ew, size=(x.size(0), x.size(0)))

    def message(self, x_j, edge_weight, index, ptr, size_i):
        ew = softmax(edge_weight, index, ptr, size_i)
        return ew.view(-1, 1) * x_j

    def update(self, aggr_out):
        return aggr_out + self.bias


class BrainGNN(nn.Module):
    def __init__(self, indim: int, R: int, nclass: int = 2, k: int = 8, ratio: float = 0.5,
                 dim1: int = 32, dim2: int = 32, dim3: int = 512, dropout: float = 0.5):
        super().__init__()
        self.indim, self.R, self.dim1, self.dim2 = indim, R, dim1, dim2
        self.dropout = dropout
        self.n1 = nn.Sequential(nn.Linear(R, k, bias=False), nn.ReLU(), nn.Linear(k, dim1 * indim))
        self.conv1 = MyNNConv(indim, dim1, self.n1)
        self.pool1 = TopKPooling(dim1, ratio=ratio, multiplier=1, nonlinearity=torch.sigmoid)
        self.n2 = nn.Sequential(nn.Linear(R, k, bias=False), nn.ReLU(), nn.Linear(k, dim2 * dim1))
        self.conv2 = MyNNConv(dim1, dim2, self.n2)
        self.pool2 = TopKPooling(dim2, ratio=ratio, multiplier=1, nonlinearity=torch.sigmoid)
        self.fc1 = nn.Linear((dim1 + dim2) * 2, dim2)
        self.bn1 = nn.BatchNorm1d(dim2)
        self.fc2 = nn.Linear(dim2, dim3)
        self.bn2 = nn.BatchNorm1d(dim3)
        self.fc3 = nn.Linear(dim3, nclass)
        self._tag = "braingnn"

    @property
    def tag(self):
        return self._tag

    def forward(self, x, edge_index, batch, edge_attr, pos):
        x = self.conv1(x, edge_index, edge_attr, pos)
        x, edge_index, edge_attr, batch, perm, score1 = self.pool1(x, edge_index, edge_attr.squeeze(), batch)
        pos = pos[perm]
        x1 = torch.cat([gmp(x, batch), gap(x, batch)], dim=1)
        x = self.conv2(x, edge_index, edge_attr, pos)
        x, edge_index, edge_attr, batch, perm, score2 = self.pool2(x, edge_index, edge_attr.squeeze(), batch)
        x2 = torch.cat([gmp(x, batch), gap(x, batch)], dim=1)
        x = torch.cat([x1, x2], dim=1)
        x = F.dropout(F.relu(self.bn1(self.fc1(x))), p=self.dropout, training=self.training)
        x = F.dropout(F.relu(self.bn2(self.fc2(x))), p=self.dropout, training=self.training)
        x = F.log_softmax(self.fc3(x), dim=-1)
        # vetor de projeção do pooling em select.weight (PyG 2.8); scores p/ as losses/interpretabilidade
        return x, self.pool1.select.weight, self.pool2.select.weight, torch.sigmoid(score1), torch.sigmoid(score2)


# ── Losses do BrainGNN ───────────────────────────────────────────────────────
def topk_loss(s, ratio):
    """Empurra scores selecionados→1, não-selecionados→0 (BCE sobre scores ordenados)."""
    if ratio > 0.5:
        ratio = 1 - ratio
    s = s.sort(dim=1).values
    return (-torch.log(s[:, -int(s.size(1) * ratio):] + EPS).mean()
            - torch.log(1 - s[:, :int(s.size(1) * ratio)] + EPS).mean())


def consist_loss(s):
    """Group-level consistency: sujeitos da MESMA classe → vetores de score similares (Tr(SᵀLS))."""
    if len(s) == 0:
        return torch.tensor(0.0, device=s.device if hasattr(s, "device") else None)
    s = torch.sigmoid(s)
    W = torch.ones(s.shape[0], s.shape[0], device=s.device)
    D = torch.eye(s.shape[0], device=s.device) * torch.sum(W, dim=1)
    L = D - W
    return torch.trace(s.t() @ L @ s) / (s.shape[0] * s.shape[0])
