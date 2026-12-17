"""Testes do EdgeLogitResidual: começa idêntico ao logreg (head zero) e o gradiente flui no pathway de aresta."""
from __future__ import annotations

import numpy as np
import torch

from sigma.models.edge_logit_residual import EdgeLogitResidual


def _edges(N, M, seed=0):
    rng = np.random.default_rng(seed)
    iu = np.triu_indices(N, k=1)
    sel = rng.choice(len(iu[0]), size=M, replace=False)
    return torch.tensor(iu[0][sel]), torch.tensor(iu[1][sel])


def test_comeca_igual_ao_logreg():
    """head inicia em zero → logit combinado == lm_logit (resíduo do edge = 0)."""
    N, M, L, B = 12, 20, 116, 6
    src, dst = _edges(N, M)
    m = EdgeLogitResidual(N, src, dst, d=16).eval()
    ts = torch.randn(B, N, L); lm = torch.randn(B)
    out = m(ts, lm)
    assert torch.allclose(out, lm, atol=1e-6)          # começa EXATAMENTE no logreg


def test_edge_aprende_apos_passo():
    """head zero-init: o head aprende no passo 1; o encoder recebe gradiente do passo 2 em diante."""
    N, M, L, B = 12, 16, 116, 6
    src, dst = _edges(N, M)
    m = EdgeLogitResidual(N, src, dst, d=16)
    opt = torch.optim.Adam(m.parameters(), lr=1e-2)
    ts, lm = torch.randn(B, N, L), torch.randn(B)
    out = m(ts, lm); (out ** 2).mean().backward()
    assert m.head.weight.grad.abs().sum() > 0          # head aprende já no passo 1
    opt.step(); opt.zero_grad()
    out = m(ts, lm); (out ** 2).mean().backward()
    assert m.enc.net[0].weight.grad.abs().sum() > 0     # encoder recebe gradiente após o head sair de zero
