"""Port do modelo DUAL-PATHWAY de Han et al. 2026 (npj AI 2:19, "Rethinking functional brain
connectome analysis: do graph deep learning models help?"), repo LearningKeqi/RethinkingBCA.

POR QUE PORTAR: o paper deles usa split estratificado POR SITE (StratifiedShuffleSplit com
stratified=site — ver auditoria em MODELS_CATALOG), o que garante por construção que todo site
apareça em treino E teste. Queremos saber se a conclusão ("GDL não ajuda") sobrevive sob LOSO,
onde o site de teste nunca foi visto. Para isso o modelo precisa rodar na NOSSA coorte (N=884,
mean FD<0.20) — comparar o número deles com o nosso confundiria protocolo com coorte.

ARQUITETURA (fiel ao runscripts/table1/dual_pathway_abide.sh):
  via LINEAR (nonaggr):  triângulo superior da FC Pearson (R(R−1)/2) → Linear(→2)
  via GRAFO  (aggr):     BOLD → CNN1D por ROI → GAT → LayerNorm → flatten(R·H) → Linear(→2)
  saída = nonaggr_fc(c₁·LM) + aggr_fc(c₂·GNN)          [c₁=c₂=1 na config ABIDE]

  - encoder de nó: Conv1d(1→hidden, k=3, pad=1) → ReLU → AdaptiveMaxPool1d(1) → Linear(→emb).
    Aplicado por (sujeito, ROI) na série BOLD. É o ponto do paper: features de nó vêm da série
    temporal, NÃO do connection profile (linha da FC), para evitar a redundância low-rank que
    causa over-smoothing.
  - grafo: adjacência BINÁRIA r>0 + self-loops (sparse_ratio=1, only_positive_corr=True,
    binary_sparse=True). É um grafo DENSO (~50% das arestas) — coerente com a tese deles.
  - GAT: torch_geometric.nn.models.GAT(in=emb, hidden=H, layers=L, heads=nh).

DESVIOS CONSCIENTES do código original (todos documentados e justificados):
  1. Usamos o `GAT` de fábrica do PyG em vez do `Exp_GAT` deles. `Exp_GAT` reimplementa o forward
     do BasicGNN apenas para capturar pesos de atenção e embeddings por camada (diagnóstico de
     over-smoothing); a matemática do forward é idêntica à do pai. Não precisamos de atenção aqui.
  2. Construção do edge_index é vetorizada (nonzero na matriz batched) em vez do laço por sujeito
     do `transfer_data`. Resultado idêntico, ordem das arestas idêntica (nonzero é row-major).
  3. Séries truncadas a um T comum (o original usa comprimento fixo do abide.npy do BrainGB).
     Nosso ABIDE tem 78–316 volumes; truncar é obrigatório para formar batch.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.nn.models import GAT


class TimeSeriesCNN(nn.Module):
    """CNN1D por ROI: (B, R, T) → (B, R, emb). Idêntico a Learnable_Nodefeature/time_series.py."""

    def __init__(self, hidden_size: int, embedding_size: int):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=hidden_size, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveMaxPool1d(1),
        )
        self.fc = nn.Linear(hidden_size, embedding_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, R, T = x.shape
        x = x.reshape(B * R, 1, T)          # canal único, série por ROI
        h = self.cnn(x).squeeze(dim=2)      # (B·R, hidden)
        return self.fc(h).view(B, R, -1)    # (B, R, emb)


def dense_to_edge_index(adj: torch.Tensor) -> torch.Tensor:
    """(B, R, R) binária → edge_index (2, E) em blocos-diagonais, como o transfer_data original."""
    B, R, _ = adj.shape
    b, i, j = adj.nonzero(as_tuple=True)
    off = b * R
    return torch.stack([i + off, j + off], dim=0)


class DualPathway(nn.Module):
    """LM (FC vetorizada) + GAT (features de nó da série BOLD). Saída = soma das duas cabeças."""

    def __init__(self, n_rois: int, ts_hidden: int = 32, node_emb: int = 32,
                 gnn_hidden: int = 32, gnn_layers: int = 2, gnn_heads: int = 2,
                 n_classes: int = 2):
        super().__init__()
        self.n_rois = n_rois
        self.node_encoder = TimeSeriesCNN(ts_hidden, node_emb)
        self.gnn = GAT(in_channels=node_emb, hidden_channels=gnn_hidden,
                       num_layers=gnn_layers, heads=gnn_heads)
        self.norm0 = nn.LayerNorm(gnn_hidden)

        n_edges = n_rois * (n_rois - 1) // 2          # has_self_loop=false → offset 1
        self.nonaggr_fc = nn.Linear(n_edges, n_classes, bias=True)
        self.aggr_fc = nn.Linear(gnn_hidden * n_rois, n_classes, bias=True)

        # coeficientes de mistura das vias (nonaggr_coef/aggr_coef=1 na config ABIDE)
        self.nonaggr_coefficient = 1.0
        self.aggr_coefficient = 1.0

        iu = torch.triu_indices(n_rois, n_rois, offset=1)
        self.register_buffer("iu_row", iu[0])
        self.register_buffer("iu_col", iu[1])

    def forward(self, time_series: torch.Tensor, fc: torch.Tensor,
                adj: torch.Tensor) -> torch.Tensor:
        """time_series (B,R,T) · fc (B,R,R) Pearson · adj (B,R,R) binária."""
        B = fc.shape[0]

        # via grafo
        x = self.node_encoder(time_series)                     # (B, R, emb)
        edge_index = dense_to_edge_index(adj)
        h = self.gnn(x.reshape(B * self.n_rois, -1), edge_index)
        h = h.reshape(B, self.n_rois, -1)
        h = self.norm0(h).reshape(B, -1)                       # (B, R·hidden)

        # via linear
        lm = fc[:, self.iu_row, self.iu_col]                   # (B, R(R−1)/2)

        return (self.nonaggr_fc(self.nonaggr_coefficient * lm)
                + self.aggr_fc(self.aggr_coefficient * h))

    def set_pathway_trainable(self, linear_pathway: bool) -> None:
        """Congela/descongela a cabeça linear (schedule de pré-treino do original: a via LM fica
        congelada nas primeiras `pretrain_lower_epoch` épocas para o GAT não ser dominado)."""
        for p in self.nonaggr_fc.parameters():
            p.requires_grad = linear_pathway


def cosine_lr(step: int, total_steps: int, base_lr: float, target_lr: float) -> float:
    """Schedule 'cos' do LRScheduler original (warm_up_steps=0 na config usada)."""
    import math
    ratio = min(max(step / max(total_steps, 1), 0.0), 1.0)
    return target_lr + (base_lr - target_lr) * (1 + math.cos(math.pi * ratio)) / 2


def mixup(*tensors, y: torch.Tensor, alpha: float = 1.0, generator=None):
    """continus_mixup_data do original: mistura features E rótulos (soft) dentro do batch.
    NOTA: o original NÃO mistura a adjacência (só time_series/node_feature/FC) — replicado aqui."""
    import numpy as np
    lam = np.random.beta(alpha, alpha) if alpha > 0 else 1.0
    idx = torch.randperm(y.size(0), device=y.device, generator=generator)
    mixed = [lam * t + (1 - lam) * t[idx] for t in tensors]
    return (*mixed, lam * y + (1 - lam) * y[idx])
