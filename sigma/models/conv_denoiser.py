"""Conv1dDenoiser — denoiser temporal auto-supervisionado do BOLD (ideia do George).

CNN1D sobre o tempo (R ROIs = canais), com extração MULTI-ESCALA (kernels 3/7/15 = padrões locais +
contexto vizinho hierárquico). Objetivo de DENOISING: entrada corrompida (ruído gaussiano) → reconstrói o
sinal limpo → o modelo aprende a estrutura temporal robusta e descarta ruído. Padding 'same' → agnóstico
ao comprimento T (treina em janelas, infere na série completa). Sem rótulos → leakage-free (tipo ComBat).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiScale(nn.Module):
    """Convoluções paralelas k=3/7/15 (mantêm T) somadas → padrões locais + contexto mais amplo."""

    def __init__(self, cin, cout):
        super().__init__()
        self.c3 = nn.Conv1d(cin, cout, 3, padding=1)
        self.c7 = nn.Conv1d(cin, cout, 7, padding=3)
        self.c15 = nn.Conv1d(cin, cout, 15, padding=7)

    def forward(self, x):
        return self.c3(x) + self.c7(x) + self.c15(x)


class Conv1dDenoiser(nn.Module):
    def __init__(self, R, hidden=64):
        super().__init__()
        self.in_ms = MultiScale(R, hidden)
        self.enc = nn.Conv1d(hidden, hidden, 7, padding=3)
        self.dec1 = nn.Conv1d(hidden, hidden, 7, padding=3)
        self.dec2 = nn.Conv1d(hidden, R, 7, padding=3)
        self._tag = "conv1d_denoiser"

    @property
    def tag(self):
        return self._tag

    def forward(self, x):                       # x: (B, R, T)
        h = F.relu(self.in_ms(x))
        h = F.relu(self.enc(h))
        h = F.relu(self.dec1(h))
        return self.dec2(h)                      # (B, R, T) sinal reconstruído/limpo
