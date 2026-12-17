"""Grafo populacional APRENDÍVEL com penalização de arestas de site (ideias do George).

Nós = sujeitos; features = FC. O modelo APRENDE a adjacência a partir das features (latent graph,
estilo DGM/Kazi 2022) — sem arestas impostas à mão. Uma penalidade na perda pune a adjacência
aprendida por conectar sujeitos do MESMO site → o grafo é forçado a cruzar sites, então a similaridade
que sobra é biológica (princípio SIGMA — estrutura não carrega site — no nível populacional).

Três regimes via flags: use_graph=False (MLP, sem grafo) · use_graph=True λ=0 (aprende ingênuo) ·
use_graph=True λ>0 (aprende site-penalizado).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class PopulationGraphLearner(nn.Module):
    def __init__(self, in_dim: int, emb_dim: int = 64, hidden: int = 64, n_classes: int = 2,
                 n_layers: int = 2, temp: float = 1.0, dropout: float = 0.3, use_graph: bool = True):
        super().__init__()
        self.use_graph = use_graph
        self.temp = temp
        self.dropout = dropout
        self.proj = nn.Sequential(nn.Linear(in_dim, emb_dim), nn.ReLU(),
                                  nn.Linear(emb_dim, emb_dim))
        self.lins = nn.ModuleList(
            [nn.Linear(in_dim if i == 0 else hidden, hidden) for i in range(n_layers)])
        self.head = nn.Linear(hidden, n_classes)
        self._tag = "popgraph"

    @property
    def tag(self) -> str:
        return self._tag

    def learn_adjacency(self, x: Tensor) -> Tensor:
        """Adjacência (N, N) por similaridade no espaço de embedding, normalizada por linha."""
        z = self.proj(x)
        sim = -torch.cdist(z, z)                      # maior = mais próximo
        return F.softmax(sim / self.temp, dim=1)

    def forward(self, x: Tensor, adj: Tensor | None = None):
        # adj FIXO (ex.: grafo demográfico) tem prioridade; senão aprende (se use_graph); senão MLP.
        if adj is not None:
            A = adj
        elif self.use_graph:
            A = self.learn_adjacency(x)
        else:
            A = None
        h = x
        for lin in self.lins:
            h = lin(h)
            if A is not None:
                h = A @ h                              # propaga sobre o grafo
            h = F.dropout(F.relu(h), p=self.dropout, training=self.training)
        return self.head(h), A


def build_demographic_adjacency(age, sex, sites, mode="none", age_tol=2.0):
    """Adjacência POPULACIONAL por DEMOGRAFIA (estilo Parisot): conecta sujeitos com mesmo sexo e
    idade próxima. mode controla o site: 'with_site' soma similaridade de site; 'exclude_site' zera
    pares de MESMO site (a ideia do George); 'none' = sem termo de site. Normalizada por linha.
    """
    import numpy as np
    age = np.asarray(age, float); sex = np.asarray(sex); sites = np.asarray(sites)
    same_sex = (sex[:, None] == sex[None, :]).astype(float)
    age_close = (np.abs(age[:, None] - age[None, :]) <= age_tol).astype(float)
    A = same_sex * age_close
    if mode == "with_site":
        A = A + (sites[:, None] == sites[None, :]).astype(float)
    elif mode == "exclude_site":
        A = A * (sites[:, None] != sites[None, :]).astype(float)   # penaliza/remove mesmo-site
    np.fill_diagonal(A, 1.0)                                        # self-loop
    A = A / A.sum(1, keepdims=True)                                # normaliza por linha
    return torch.as_tensor(A, dtype=torch.float)


def same_site_edge_mass(A: Tensor, sites: Tensor) -> Tensor:
    """Fração da massa de arestas que cai em pares de MESMO site (a penalidade a minimizar)."""
    same = (sites.view(-1, 1) == sites.view(1, -1)).float()
    return (A * same).sum() / (A.sum() + 1e-8)
