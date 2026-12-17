"""Fusão de LOGITS à la Han: logit_final = lm_logit (logreg PURO, fixo) + edge_logit (aprendido, residual).

Diferente do DualPathwayEdge (que funde no nível de FEATURE e passa a FC por um head neural, caindo p/ 0.66),
aqui o pathway linear é o LOGREG DE VERDADE (sklearn, fixo por fold = piso 0.724) e o pathway de aresta só
aprende um RESÍDUO somado ao logit. O head do edge inicia em ZERO → o modelo COMEÇA idêntico ao logreg e só se
move se a co-flutuação agregar sinal. Testa direto: o edge soma discriminação ao logreg forte?
"""
from __future__ import annotations

import torch
import torch.nn as nn

from sigma.models.edge_temporal import EdgeEncoder


class EdgeLogitResidual(nn.Module):
    def __init__(self, N, src, dst, d=32, dropout=0.5):
        super().__init__()
        self.register_buffer("src", src)               # M arestas candidatas (fixas por fold)
        self.register_buffer("dst", dst)
        M = src.numel()
        self.enc = EdgeEncoder(d)
        self.alpha = nn.Parameter(torch.zeros(M))
        self.gate = nn.Linear(d, 1)
        self.proj = nn.Linear(d, 1)
        self.emb = nn.Sequential(nn.Linear(M, d), nn.ReLU(), nn.Dropout(dropout))
        self.head = nn.Linear(d, 1)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)   # começa em resíduo 0 = logreg puro
        self.last_g = None

    def _coflut(self, ts):
        a = ts[:, self.src, :]; b = ts[:, self.dst, :]
        return torch.stack([a * b, (a - b).abs(), a + b], dim=2)

    def edge_logit(self, ts):
        B, M = ts.size(0), self.src.numel()
        q = self._coflut(ts).reshape(B * M, 3, ts.size(-1))
        z = self.enc(q).reshape(B, M, -1)
        g = torch.sigmoid(self.alpha[None, :] + self.gate(z).squeeze(-1))
        self.last_g = g.detach()
        H = g * self.proj(z).squeeze(-1)               # (B,M) readout por-aresta
        return self.head(self.emb(H)).squeeze(-1)      # (B,) logit residual

    def forward(self, ts, lm_logit):
        """lm_logit: (B,) log-odds FIXO do logreg. Retorna logit combinado (B,) = lm + edge."""
        return lm_logit + self.edge_logit(ts)
