"""PR-11 — Atribuição → redes Yeo (AttributionTools).

Saliência por gradiente mapeada aos nós → agregada por rede Yeo → enriquecimento contra regiões
ASD conhecidas (DMN, social brain).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch


class AttributionTools:
    def __init__(self, n_perm: int = 2000, seed: int = 0):
        self.n_perm = n_perm
        self.seed = seed

    def node_saliency(self, model, data, target_class: int = 1) -> np.ndarray:
        """|∂ logit_target / ∂ x| somado nas features → atribuição por nó (N,)."""
        model.eval()
        x = data.x.clone().detach().requires_grad_(True)
        batch = getattr(data, "batch", None)
        if batch is None:
            batch = torch.zeros(x.shape[0], dtype=torch.long)
        out = model(x, data.edge_index, data.edge_attr, batch)
        model.zero_grad()
        out[:, target_class].sum().backward()
        return x.grad.abs().sum(dim=1).detach().cpu().numpy()

    @staticmethod
    def yeo_attribution(node_attr: np.ndarray, yeo: np.ndarray, n_nets: int) -> np.ndarray:
        """Média da atribuição por rede Yeo → (n_nets,)."""
        node_attr = np.asarray(node_attr)
        yeo = np.asarray(yeo)
        return np.array([node_attr[yeo == k].mean() if (yeo == k).any() else 0.0
                         for k in range(n_nets)])

    def enrichment(self, net_attr: np.ndarray, target_nets: Sequence[int]) -> float:
        """p de enriquecimento (permutação): atribuição média das redes-alvo é alta por acaso?"""
        net_attr = np.asarray(net_attr, dtype=float)
        target = np.asarray(target_nets, dtype=int)
        observed = net_attr[target].mean()
        rng = np.random.default_rng(self.seed)
        k = len(target)
        null = np.array([net_attr[rng.choice(len(net_attr), k, replace=False)].mean()
                         for _ in range(self.n_perm)])
        return float((np.sum(null >= observed) + 1) / (self.n_perm + 1))
