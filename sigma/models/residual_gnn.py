"""ResidualGNN — GCN com CONEXÕES RESIDUAIS + Jumping-Knowledge (o fix padrão p/ over-smoothing, à la JKNet/
GCNII). Ablação da tese: o over-smoothing do Han é 'consertável' com skip-connections? Previsão: sim (a métrica
de smoothness estabiliza em profundidade) MAS o AUC NÃO supera o linear — o ramo de MP não adiciona sinal, o
modelo no melhor caso converge p/ a solução skip-dominante (~linear). Node feature = perfil de FC; arestas = FC.

Toggle `residual`: True = h ← h + MP(h) (anti over-smoothing); False = h ← MP(h) (colapsa em profundidade).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import ChebConv, GCNConv, JumpingKnowledge, global_max_pool, global_mean_pool


class ResidualGNN(nn.Module):
    def __init__(self, indim, hidden=64, n_layers=4, nclass=2, dropout=0.5, residual=True, jk="cat",
                 conv="gcn", cheb_k=3):
        """conv: 'gcn' (GCNConv) ou 'cheb' (ChebConv espectral, K=cheb_k — filtro espectral localizado, à la
        Ashrafi&Kabir 2025). ChebConv é o GNN ESPECTRAL de Chebyshev no grafo do cérebro (não testado antes)."""
        super().__init__()
        self.residual = residual
        self.dropout = dropout
        self.conv_type = conv
        self.lin_in = nn.Linear(indim, hidden)
        if conv == "cheb":
            self.convs = nn.ModuleList([ChebConv(hidden, hidden, K=cheb_k) for _ in range(n_layers)])
        else:
            self.convs = nn.ModuleList([GCNConv(hidden, hidden) for _ in range(n_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(n_layers)])
        self.jk = JumpingKnowledge(jk, channels=hidden, num_layers=n_layers) if jk else None
        rd = hidden * n_layers if jk == "cat" else hidden
        self.head = nn.Sequential(nn.Linear(rd * 2, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, nclass))

    def forward(self, x, edge_index, batch, edge_attr=None, pos=None):
        ew = edge_attr.view(-1) if edge_attr is not None else None      # |pcorr| ≥ 0 (GCNConv normaliza)
        h = F.relu(self.lin_in(x))
        xs = []
        for conv, norm in zip(self.convs, self.norms):
            m = F.relu(norm(conv(h, edge_index, ew)))
            m = F.dropout(m, p=self.dropout, training=self.training)
            h = h + m if self.residual else m                          # RESIDUAL vs plain MP
            xs.append(h)
        h = self.jk(xs) if self.jk is not None else h
        r = torch.cat([global_mean_pool(h, batch), global_max_pool(h, batch)], dim=1)
        return F.log_softmax(self.head(r), dim=-1)

    @torch.no_grad()
    def smoothness(self, x, edge_index, batch, edge_attr=None):
        """Métrica de over-smoothing: distância média par-a-par dos embeddings finais (menor = mais smooth)."""
        ew = edge_attr.view(-1) if edge_attr is not None else None
        h = F.relu(self.lin_in(x))
        for conv, norm in zip(self.convs, self.norms):
            m = F.relu(norm(conv(h, edge_index, ew)))
            h = h + m if self.residual else m
        h = F.normalize(h, dim=-1)
        return float(torch.pdist(h).mean())
