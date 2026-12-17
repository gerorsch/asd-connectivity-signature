"""GNN hierárquica de dois níveis (estilo Hi-GCN) — o modelo central do SIGMA.

Nível 1 (cérebro, por sujeito): GINEConv sobre o grafo de ROIs (nós = perfil de FC; arestas =
scaffold geométrico ⊕ FC, edge_attr multidimensional) → global pool → embedding do sujeito.
Nível 2 (populacional): GCN sobre o grafo de SUJEITOS (arestas demográficas site-debiased, fixas)
→ embedding refinado (viés de site atenuado).
Cabeça → ASD/TD. Treinável end-to-end; gradiente flui pelos dois níveis.

use_pop=False ou pop_adj=None → só o nível cérebro (ablação: sem grafo populacional).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.nn import GINEConv, BatchNorm, global_add_pool


class HierarchicalBrainPopGNN(nn.Module):
    def __init__(self, node_in: int, edge_dim: int = 3, brain_hidden: int = 64, emb_dim: int = 64,
                 n_brain_layers: int = 2, pop_hidden: int = 64, n_pop_layers: int = 1,
                 n_classes: int = 2, dropout: float = 0.3, use_pop: bool = True):
        super().__init__()
        self.dropout = dropout
        self.use_pop = use_pop

        # ── Nível 1: encoder do cérebro (GINEConv) ───────────────────────────
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        c = node_in
        for _ in range(n_brain_layers):
            mlp = nn.Sequential(nn.Linear(c, brain_hidden), nn.ReLU(),
                                nn.Linear(brain_hidden, brain_hidden))
            self.convs.append(GINEConv(mlp, edge_dim=edge_dim, train_eps=True))
            self.bns.append(BatchNorm(brain_hidden))
            c = brain_hidden
        self.brain_out = nn.Linear(brain_hidden, emb_dim)

        # ── Nível 2: GCN populacional (adjacência fixa) ──────────────────────
        if use_pop:
            self.pop_lins = nn.ModuleList(
                [nn.Linear(emb_dim if i == 0 else pop_hidden, pop_hidden)
                 for i in range(n_pop_layers)])
        head_in = pop_hidden if use_pop else emb_dim
        self.head = nn.Sequential(nn.Linear(head_in, head_in), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(head_in, n_classes))
        self._tag = "hier_brainpop" + ("" if use_pop else "_nopop")

    @property
    def tag(self) -> str:
        return self._tag

    def brain_embed(self, x: Tensor, edge_index: Tensor, edge_attr: Tensor, batch: Tensor) -> Tensor:
        h = x
        for conv, bn in zip(self.convs, self.bns):
            h = F.relu(bn(conv(h, edge_index, edge_attr)))
            h = F.dropout(h, p=self.dropout, training=self.training)
        h = global_add_pool(h, batch)                  # (N_subj, brain_hidden)
        return self.brain_out(h)                         # (N_subj, emb_dim)

    def pop_forward(self, z: Tensor, adj: Tensor) -> Tensor:
        h = z
        for lin in self.pop_lins:
            h = adj @ lin(h)                             # propaga no grafo de sujeitos
            h = F.dropout(F.relu(h), p=self.dropout, training=self.training)
        return h

    def forward(self, brain_batch, pop_adj: Tensor | None = None) -> Tensor:
        z = self.brain_embed(brain_batch.x, brain_batch.edge_index,
                             brain_batch.edge_attr, brain_batch.batch)
        h = self.pop_forward(z, pop_adj) if (self.use_pop and pop_adj is not None) else z
        return self.head(h)
