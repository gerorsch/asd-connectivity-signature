"""PR-10 — Ablações de arquitetura (AblationGNN + factory).

Isola cada decisão de design:
- ARESTA: 'gcn' (peso escalar = gauss(dist)) vs 'gine' (edge_attr 2-D nativo) vs 'nnconv'
  (edge-conditioned, projeta edge_attr → transformação por aresta).
- NÓ: temporal-only vs ⊕ROI-embedding aprendível (nn.Embedding N×d) — toggle roi_embed.

(A ablação de denoising noglobal vs GSR é um eixo de DADOS — PR-01/PR-10 runtime — não de código.)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from torch_geometric.nn import GINEConv, GCNConv, NNConv, BatchNorm, global_add_pool

EDGE_MODES = ("gcn", "gine", "nnconv")


class AblationGNN(nn.Module):
    def __init__(self, in_channels: int, num_nodes: int, edge_mode: str = "gine",
                 roi_embed: bool = False, hidden: int = 64, n_layers: int = 2,
                 edge_dim: int = 2, emb_dim: int = 8, num_classes: int = 2, dropout: float = 0.5):
        super().__init__()
        if edge_mode not in EDGE_MODES:
            raise ValueError(f"edge_mode deve ser um de {EDGE_MODES}, recebido {edge_mode!r}")
        self.edge_mode = edge_mode
        self.roi_embed = roi_embed
        self.dropout = dropout
        self.num_nodes = num_nodes

        c_in = in_channels + (emb_dim if roi_embed else 0)
        if roi_embed:
            self.emb = nn.Embedding(num_nodes, emb_dim)

        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        for _ in range(n_layers):
            self.convs.append(self._make_conv(edge_mode, c_in, hidden, edge_dim))
            self.bns.append(BatchNorm(hidden))
            c_in = hidden
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(hidden, num_classes))
        self._tag = f"ablation_{edge_mode}" + ("_roi" if roi_embed else "")

    @staticmethod
    def _make_conv(mode, c_in, hidden, edge_dim):
        if mode == "gine":
            mlp = nn.Sequential(nn.Linear(c_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden))
            return GINEConv(mlp, edge_dim=edge_dim, train_eps=True)
        if mode == "gcn":
            return GCNConv(c_in, hidden)                     # usa peso escalar
        # nnconv: edge-conditioned (edge_attr → matriz c_in×hidden)
        enn = nn.Sequential(nn.Linear(edge_dim, hidden), nn.ReLU(), nn.Linear(hidden, c_in * hidden))
        return NNConv(c_in, hidden, nn=enn, aggr="mean")

    @property
    def tag(self) -> str:
        return self._tag

    def forward(self, x: Tensor, edge_index: Tensor, edge_attr: Tensor, batch: Tensor,
                node_id: Tensor | None = None) -> Tensor:
        if self.roi_embed:
            if node_id is None:
                raise ValueError("roi_embed=True exige node_id (índice 0..N-1 por nó)")
            x = torch.cat([x, self.emb(node_id)], dim=1)
        for conv, bn in zip(self.convs, self.bns):
            if self.edge_mode == "gcn":
                h = conv(x, edge_index, edge_attr[:, 0])     # peso escalar = gauss(dist)
            else:
                h = conv(x, edge_index, edge_attr)
            x = F.dropout(F.relu(bn(h)), p=self.dropout, training=self.training)
        return self.head(global_add_pool(x, batch))


def build_ablation_model(in_channels, num_nodes, edge_mode="gine", roi_embed=False, **kw):
    return AblationGNN(in_channels, num_nodes, edge_mode=edge_mode, roi_embed=roi_embed, **kw)
