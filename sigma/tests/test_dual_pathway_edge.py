"""Testes do DualPathwayEdge: forward, edge_off isola o pathway linear, gradiente flui nos 2 pathways."""
from __future__ import annotations

import numpy as np
import torch

from sigma.models.dual_pathway_edge import DualPathwayEdge


def _edges(N, M, seed=0):
    rng = np.random.default_rng(seed)
    iu = np.triu_indices(N, k=1)
    sel = rng.choice(len(iu[0]), size=M, replace=False)
    return torch.tensor(iu[0][sel]), torch.tensor(iu[1][sel])


def test_forward_shape():
    N, M, L, B = 12, 20, 116, 8
    src, dst = _edges(N, M)
    m = DualPathwayEdge(N, src, dst, d=16, n_demo=1)
    out = m(torch.randn(B, N, L), torch.randn(B, M), torch.randn(B, 1))
    assert out.shape == (B, 2)


def test_edge_off_isola_pathway_linear():
    """Com edge_off=True, a saída NÃO pode depender do BOLD (só do fc_vec) — pathway aprendido zerado."""
    N, M, L, B = 12, 20, 116, 6
    src, dst = _edges(N, M)
    m = DualPathwayEdge(N, src, dst, d=16, n_demo=0).eval()
    fc = torch.randn(B, M)
    out1 = m(torch.randn(B, N, L), fc, edge_off=True)
    out2 = m(torch.randn(B, N, L), fc, edge_off=True)      # BOLD diferente, mesmo fc
    assert torch.allclose(out1, out2, atol=1e-6)           # invariante ao BOLD → só o linear age
    # já com edge_off=False, o BOLD PASSA a importar
    outb = m(torch.randn(B, N, L), fc, edge_off=False)
    assert not torch.allclose(out1, outb, atol=1e-5)


def test_gradient_flui_nos_dois_pathways():
    N, M, L, B = 12, 16, 116, 6
    src, dst = _edges(N, M)
    m = DualPathwayEdge(N, src, dst, d=16, n_demo=0)
    out = m(torch.randn(B, N, L), torch.randn(B, M), edge_off=False)
    out.sum().backward()
    assert m.enc.net[0].weight.grad is not None            # pathway aprendido (edge encoder)
    assert m.head[0].weight.grad is not None               # cabeça (recebe fc_vec = pathway linear)
    assert m.head[0].weight.grad.abs().sum() > 0
