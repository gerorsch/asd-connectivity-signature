"""Edge-native dual-pathway (variante nossa do Han 2026, sob LOSO): pathway LINEAR na FC + pathway APRENDIDO de aresta.

Han: LM (logreg na FC) carrega a discriminação; GAT (features de nó via 1D-CNN no BOLD) só soma/interpreta. Nossa
versão troca o pathway aprendido de NÓ→ARESTA e o funde à FC crua:
- Pathway LINEAR (nonaggr/LM): o vetor FC das M arestas candidatas vai DIRETO à cabeça (sem bottleneck → preserva
  o poder do linear que dá ~0.72; bottleneck aqui = washing, já vimos).
- Pathway APRENDIDO (edge): EdgeEncoder(1D-CNN) sobre a co-flutuação q_ij(t) → gate → readout por-aresta →
  emb_e (d-dim). É o "extra" que pode (ou não) somar ao linear.
- Fusão: concat[fc_vec, emb_e, demo] → cabeça. edge_off=True zera emb_e → recupera o LINEAR puro (baseline controle).

Teste central: emb_e (pathway aprendido) SOMA ao pathway linear, ou o linear já esgota o sinal?
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from sigma.models.edge_temporal import EdgeEncoder


class DualPathwayEdge(nn.Module):
    def __init__(self, N, src, dst, d=32, n_demo=1, nclass=2, dropout=0.5):
        super().__init__()
        self.N = N
        self.register_buffer("src", src)          # M arestas candidatas (fixas por fold)
        self.register_buffer("dst", dst)
        M = src.numel()
        # pathway aprendido (edge)
        self.enc = EdgeEncoder(d)
        self.alpha = nn.Parameter(torch.zeros(M))
        self.gate = nn.Linear(d, 1)
        self.proj = nn.Linear(d, 1)
        self.edge_emb = nn.Sequential(nn.Linear(M, d), nn.ReLU())   # readout por-aresta (M) → emb_e (d)
        # fusão: [fc_vec (M) | emb_e (d) | demo] → cabeça
        self.head = nn.Sequential(nn.Linear(M + d + n_demo, 64), nn.BatchNorm1d(64), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(64, nclass))
        self.last_g = None

    def _coflut(self, ts):
        a = ts[:, self.src, :]; b = ts[:, self.dst, :]
        return torch.stack([a * b, (a - b).abs(), a + b], dim=2)

    def edge_pathway(self, ts):
        """emb_e (B,d) do pathway aprendido de aresta."""
        B, M = ts.size(0), self.src.numel()
        q = self._coflut(ts).reshape(B * M, 3, ts.size(-1))
        z = self.enc(q).reshape(B, M, -1)
        g = torch.sigmoid(self.alpha[None, :] + self.gate(z).squeeze(-1))
        self.last_g = g.detach()
        H_edge = g * self.proj(z).squeeze(-1)              # (B,M) readout por-aresta, sem agregar
        return self.edge_emb(H_edge)                       # (B,d)

    def forward(self, ts, fc_vec, demo=None, edge_off=False):
        emb_e = self.edge_pathway(ts)
        if edge_off:
            emb_e = torch.zeros_like(emb_e)                # ablação: só o pathway linear (FC)
        parts = [fc_vec, emb_e] + ([demo] if demo is not None else [])
        return F.log_softmax(self.head(torch.cat(parts, dim=1)), dim=-1)
