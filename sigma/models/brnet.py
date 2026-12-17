"""BR-Net (Adeli et al., WACV 2021) sobre o nosso grafo — NORMALIZA idade por independência estatística.

Três módulos (ver RELATED_WORK §4):
- FE  = BrainGNNDyn (full-connected gated) → embedding z (o substrato que recupera a estrutura DMN);
- C   = classificador ASD/TD sobre [z ‖ sexo];
- BP  = preditor de IDADE (regressão) sobre z (o adversário).

Loss adversarial = corr²(idade, idade_predita) batch-level (Pearson²; NÃO MSE). FE minimiza corr² (apaga
idade), BP maximiza (prevê idade). Garantia (Teorema 1): corr→0 ⇒ mean-independence.

A âncora anti-overcorrection (nossa adaptação) e o schedule min-max ficam no trainer (run_brnet.py); aqui
só a arquitetura + a corr².
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from sigma.models.braingnn_dyn import BrainGNNDyn

EPS = 1e-8


def corr2(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Correlação de Pearson ao quadrado entre dois vetores (batch-level). Diferenciável, em [0,1]."""
    a = a.view(-1); b = b.view(-1)
    a = a - a.mean(); b = b - b.mean()
    denom = a.norm() * b.norm() + EPS
    r = (a * b).sum() / denom
    return r * r


class BRNet(nn.Module):
    def __init__(self, R, indim=None, dim_z=None, n_sex=1, nclass=2, edge_dim=3, k=8, ratio=0.5,
                 dropout=0.5, head_hidden=64, bp_hidden=32):
        super().__init__()
        indim = indim or R
        self.fe = BrainGNNDyn(indim=indim, R=R, nclass=nclass, k=k, ratio=ratio, dropout=dropout,
                              edge_dim=edge_dim, edge_mode="gated")
        z = self.fe.embed_dim if hasattr(self.fe, "embed_dim") else (32 + 32) * 2
        self.z_dim = z
        self.n_sex = n_sex
        self.clf = nn.Sequential(nn.Linear(z + n_sex, head_hidden), nn.BatchNorm1d(head_hidden),
                                 nn.ReLU(), nn.Dropout(dropout), nn.Linear(head_hidden, nclass))
        self.bp = nn.Sequential(nn.Linear(z, bp_hidden), nn.ReLU(), nn.Linear(bp_hidden, 1))  # idade
        self._tag = "brnet"

    @property
    def tag(self):
        return self._tag

    def embed(self, x, edge_index, batch, edge_attr, pos):
        return self.fe.embed(x, edge_index, batch, edge_attr, pos)        # (z, s1, s2)

    def classify(self, z, sex=None):
        h = torch.cat([z, sex], dim=1) if (sex is not None and self.n_sex > 0) else z
        return F.log_softmax(self.clf(h), dim=-1)

    def predict_age(self, z):
        return self.bp(z).view(-1)

    def forward(self, x, edge_index, batch, edge_attr, pos, sex=None):
        z, s1, s2 = self.embed(x, edge_index, batch, edge_attr, pos)
        return dict(logits=self.classify(z, sex), age_pred=self.predict_age(z), z=z, s1=s1, s2=s2)
