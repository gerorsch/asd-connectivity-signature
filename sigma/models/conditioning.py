"""Condicionamento demográfico — a assimetria-chave da tese (ver asd-connectivity-neuroscience):

- IDADE = MODULADOR do sinal (inversão desenvolvimental hyper→hypo) → CONDICIONAR via FiLM.
- SITE / FD / EYE-STATUS = nuisance de aquisição → REMOVER via adversário com gradient reversal (GRL).

Componentes reusáveis pelo BrainGNNPlus (Stages 2-3). Mantidos separados do piso fiel (braingnn.py).
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.autograd import Function


class _GradReverse(Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.lambd, None


def grad_reverse(x, lambd: float = 1.0):
    """Gradient Reversal Layer: identidade no forward, gradiente negado (×λ) no backward."""
    return _GradReverse.apply(x, lambd)


class FiLM(nn.Module):
    """Feature-wise Linear Modulation: z ← γ(c)·z + β(c), com c = covariável (idade normalizada).

    γ,β vêm de uma MLP da covariável → condiciona a representação SEM injetar a covariável como
    feature crua (que vazaria escala de site). γ inicia perto de 1, β perto de 0 (identidade)."""

    def __init__(self, dim: int, cond_dim: int = 1, hidden: int = 16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(cond_dim, hidden), nn.ReLU(), nn.Linear(hidden, 2 * dim))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)                # início = identidade (γ=1, β=0)
        self.dim = dim

    def forward(self, z, c):
        gb = self.net(c)
        gamma, beta = gb[:, : self.dim], gb[:, self.dim:]
        return (1.0 + gamma) * z + beta


class AdversaryHead(nn.Module):
    """Cabeça adversária sobre representação revertida por GRL → prevê um nuisance (site/eye/fd-bin).
    Treinar a tarefa empurra o encoder a apagar o que esta cabeça consegue prever (invariância)."""

    def __init__(self, dim: int, n_classes: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, n_classes))

    def forward(self, z, lambd: float = 1.0):
        return self.net(grad_reverse(z, lambd))
