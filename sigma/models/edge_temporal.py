"""EdgeTemporalNet (Modelo 2/3) — GNN EDGE-NATIVE: aprende embeddings/máscara de CONEXÕES a partir da
co-flutuação BOLD pareada, em vez de embeddings de ROI (que sofrem over-smoothing — Han 2026).

Por aresta (i,j): série de co-flutuação q_ij(t) = [x_i·x_j, |x_i−x_j|, x_i+x_j] (Pearson = média de x_i·x_j).
- Edge temporal encoder: 1D-CNN compartilhado sobre q_ij(t) → z_ij.
- Gate diferenciável g_ij = σ(α_ij + MLP(z_ij)): α_ij = componente de GRUPO (param por aresta), MLP = SUJEITO.
- (opcional, Modelo 3) edge message passing via ENDPOINT-AGGREGATION — O(arestas), não O(line graph):
  agrega z das arestas em cada ROI e cada aresta lê dos seus 2 endpoints. NÃO materializa os ~8M.
- Readout: H = Σ g_ij·φ(z_ij) [‖ covariáveis] → cabeça → diagnóstico.

q_ij é computado no forward (GPU) a partir das séries → não materializa/cacheia o tensor gigante.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class EdgeEncoder(nn.Module):
    """1D-CNN compartilhado sobre q_ij(t) (3 canais) → z_ij (d). Pool temporal médio."""

    def __init__(self, d=32, ch=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(3, ch, 7, padding=3), nn.ReLU(),
            nn.Conv1d(ch, ch, 7, padding=3), nn.ReLU(),
            nn.Conv1d(ch, d, 7, padding=3), nn.ReLU())

    def forward(self, q):                    # q: (M, 3, L) → (M, d)
        return self.net(q).mean(dim=-1)


class EdgeMP(nn.Module):
    """Edge message passing por ENDPOINT-AGGREGATION (= line-graph conv, sem materializar o line graph)."""

    def __init__(self, d):
        super().__init__()
        self.upd = nn.Sequential(nn.Linear(3 * d, d), nn.ReLU())

    def forward(self, z, src, dst, N):       # z: (B, M, d)
        B, M, d = z.shape
        agg = z.new_zeros(B, N, d)
        cnt = z.new_zeros(B, N, 1)
        agg.index_add_(1, src, z); agg.index_add_(1, dst, z)            # soma arestas em cada ROI endpoint
        cnt.index_add_(1, src, torch.ones(B, M, 1, device=z.device))
        cnt.index_add_(1, dst, torch.ones(B, M, 1, device=z.device))
        agg = agg / cnt.clamp_min(1.0)
        # cada aresta lê dos seus 2 endpoints; resíduo (evita over-smoothing)
        return z + self.upd(torch.cat([z, agg[:, src], agg[:, dst]], dim=-1))


class EdgeTemporalNet(nn.Module):
    """readout:
    - "edge" (DEFAULT, validado): cada aresta → escalar g_ij·proj(z_ij) → head sobre as M arestas.
      PRESERVA a identidade da aresta (o linear vence por NÃO agregar) → recupera ~0.71 (= linear).
    - "mean" (washing, só p/ ablação): H = Σ g_ij·φ(z_ij)/M. Colapsa as M arestas num vetor d-dim e
      LAVA o sinal — não fita nem o treino (train AUC ~0.6). Mantido p/ documentar o aggregation-washing.
    """

    def __init__(self, N, src, dst, d=32, n_demo=1, nclass=2, dropout=0.5, mp_layers=0, readout="edge"):
        super().__init__()
        self.N, self.readout = N, readout
        self.register_buffer("src", src)     # endpoints das M arestas candidatas (fixas por fold)
        self.register_buffer("dst", dst)
        M = src.numel()
        self.enc = EdgeEncoder(d)
        self.alpha = nn.Parameter(torch.zeros(M))         # gate de GRUPO (por aresta)
        self.gate = nn.Linear(d, 1)                        # gate de SUJEITO (de z)
        self.mps = nn.ModuleList([EdgeMP(d) for _ in range(mp_layers)])
        self.phi = nn.Linear(d, d)                         # readout "mean"
        self.proj = nn.Linear(d, 1)                        # readout "edge": aresta → escalar
        in_dim = (M if readout == "edge" else d) + n_demo
        self.head = nn.Sequential(nn.Linear(in_dim, 64), nn.BatchNorm1d(64), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(64, nclass))
        self.last_g = None                                 # cache das máscaras (interpretabilidade)

    def _coflut(self, ts):                                 # ts (B,N,L) → q (B,M,3,L)
        a = ts[:, self.src, :]; b = ts[:, self.dst, :]     # (B,M,L)
        return torch.stack([a * b, (a - b).abs(), a + b], dim=2)

    def _readout(self, ts):
        """Série BOLD → readout do sujeito H (SEM demo) + gate g. FONTE ÚNICA p/ forward E embed."""
        B = ts.size(0); M = self.src.numel()
        q = self._coflut(ts).reshape(B * M, 3, ts.size(-1))
        z = self.enc(q).reshape(B, M, -1)                  # (B,M,d) embeddings de aresta
        for mp in self.mps:
            z = mp(z, self.src, self.dst, self.N)
        g = torch.sigmoid(self.alpha[None, :] + self.gate(z).squeeze(-1))   # (B,M) máscara
        self.last_g = g.detach()
        if self.readout == "edge":
            H = g * self.proj(z).squeeze(-1)               # (B,M): escalar por aresta, SEM agregar
        else:                                              # "mean": colapsa as arestas (washing)
            H = (g.unsqueeze(-1) * self.phi(z)).sum(dim=1) / M
        return H, g

    def forward(self, ts, demo=None):
        H, g = self._readout(ts)
        if demo is not None:
            H = torch.cat([H, demo], dim=1)
        return F.log_softmax(self.head(H), dim=-1), g

    @torch.no_grad()
    def embed(self, ts):
        """Readout do sujeito (M-dim p/ readout='edge'; d-dim p/ 'mean'), SEM demo — p/ ComBat/harmonização.
        MESMO H que o forward alimenta na cabeça (fonte única _readout) → sem risco de divergência."""
        self.eval()
        return self._readout(ts)[0]
