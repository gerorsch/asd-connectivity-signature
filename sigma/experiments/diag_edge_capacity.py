"""Teste de CAPACIDADE do EdgeTemporalNet: o modelo fita o TREINO em sinal de correlação real?

A escada de seleção (diag_edge_ladder) provou que as M=2000 arestas candidatas CONTÊM o sinal
(logreg linear nelas = 0.714). Logo o near-chance do EdgeNet vem da ARQUITETURA. Este script treina o
EdgeTemporalNet num split fixo (held-out = 1 site) e reporta TRAIN AUC e VAL AUC por época —
separando as hipóteses:
  • train AUC trava ~0.5  → underfit/washing FUNDAMENTAL (a média sobre arestas mata o sinal em amostra)
  • train AUC sobe, val cai → overfit (ajustável por regularização)
  • train e val sobem      → era só hiperparâmetro/épocas

Também compara contra um CONTROLE sem washing: readout = concat dos gated-Pearson das M arestas →
linear (preserva identidade de aresta). Se o controle fita e o EdgeNet não, o readout-média é a causa.

  python -m sigma.experiments.diag_edge_capacity --atlas cc200 --M 2000 --epochs 60
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from sigma import config
from sigma.eval.loso import stratified_val_indices
from sigma.experiments.braingnn_data import build_connectomes
from sigma.experiments.roiseries import load_roiseries
from sigma.experiments.run_edgenet import _candidate_edges, _prep_ts
from sigma.models.edge_temporal import EdgeTemporalNet

_ROIS = {"cc200": ("rois_cc200", "_rois_cc200.1D"), "cc400": ("rois_cc400", "_rois_cc400.1D")}


class EdgeNoWash(nn.Module):
    """CONTROLE: mesmo encoder+gate, MAS readout preserva identidade de aresta (sem média).
    H = vetor dos g_ij·(escalar por aresta) → Linear. = 'linear sobre features de aresta aprendidas'."""

    def __init__(self, N, src, dst, d=32):
        super().__init__()
        from sigma.models.edge_temporal import EdgeEncoder
        self.register_buffer("src", src); self.register_buffer("dst", dst)
        M = src.numel()
        self.enc = EdgeEncoder(d)
        self.alpha = nn.Parameter(torch.zeros(M))
        self.gate = nn.Linear(d, 1)
        self.proj = nn.Linear(d, 1)          # cada aresta → 1 escalar (NÃO some sobre arestas)
        self.head = nn.Sequential(nn.Linear(M + 1, 64), nn.BatchNorm1d(64), nn.ReLU(),
                                  nn.Dropout(0.5), nn.Linear(64, 2))

    def forward(self, ts, demo=None):
        B = ts.size(0)
        a = ts[:, self.src, :]; b = ts[:, self.dst, :]
        q = torch.stack([a * b, (a - b).abs(), a + b], dim=2).reshape(B * self.src.numel(), 3, ts.size(-1))
        z = self.enc(q).reshape(B, self.src.numel(), -1)
        g = torch.sigmoid(self.alpha[None] + self.gate(z).squeeze(-1))       # (B,M)
        feat = g * self.proj(z).squeeze(-1)                                  # (B,M) por-aresta, sem somar
        H = torch.cat([feat, demo], dim=1) if demo is not None else feat
        return F.log_softmax(self.head(H), dim=-1), g


@torch.no_grad()
def _auc(model, TS, y, sex, idx, device, bs=32):
    model.eval(); ps = []
    for s in range(0, len(idx), bs):
        b = idx[s:s + bs]
        ts = torch.from_numpy(TS[b]).to(device)
        sx = torch.from_numpy(sex[b][:, None].astype(np.float32)).to(device)
        ps.extend(torch.exp(model(ts, sx)[0])[:, 1].cpu().numpy().tolist())
    return roc_auc_score(y[idx], np.array(ps))


def _run_model(make_model, TS, y, sex, tr, va, src, dst, N, device, epochs, lr, tag):
    torch.manual_seed(42)
    model = make_model().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    print(f"\n--- {tag} ({sum(p.numel() for p in model.parameters())/1e3:.0f}k params) ---", flush=True)
    for ep in range(epochs):
        model.train()
        perm = np.random.RandomState(ep).permutation(tr)
        for s in range(0, len(perm), 16):
            b = perm[s:s + 16]
            if len(b) < 2:
                continue
            ts = torch.from_numpy(TS[b]).to(device)
            yy = torch.tensor(y[b]).to(device)
            sx = torch.from_numpy(sex[b][:, None].astype(np.float32)).to(device)
            opt.zero_grad()
            out, g = model(ts, sx)
            loss = F.nll_loss(out, yy) + 1e-3 * g.mean()
            loss.backward(); opt.step()
        if ep % 5 == 0 or ep == epochs - 1:
            tra = _auc(model, TS, y, sex, tr, device)
            vaa = _auc(model, TS, y, sex, va, device)
            print(f"  ep {ep:3d}  train AUC={tra:.3f}  val AUC={vaa:.3f}", flush=True)


def main(atlas="cc200", strategy="filt_global", M=2000, L=116, epochs=60, lr=1e-3,
         heldout="NYU"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    sub, suffix = _ROIS[atlas]
    data = load_roiseries(str(config.DATA_ROOT / "ABIDE_I" / "cpac" / strategy / sub),
                          str(config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv"),
                          suffix, fd_thresh=config.FD_THRESH)
    y, sites = data["y"], data["sites"]
    sex = (data["sex"] == 2).astype(np.float32)
    fc, _ = build_connectomes(data["ts"], tag=f"{atlas}_{strategy}")
    N = fc.shape[1]
    TS = _prep_ts(data["ts"], L=L)

    pool = np.where(sites != heldout)[0]
    tr_rel, va_rel = stratified_val_indices(y[pool], 0.15, 42)
    tr, va = pool[tr_rel], pool[va_rel]
    src, dst = _candidate_edges(fc, pool, M)
    src, dst = src.to(device), dst.to(device)
    config.setup_determinism(42)
    print(f"[setup] {atlas} held-out={heldout} · train={len(tr)} val={len(va)} · N={N} M={M} L={L}",
          flush=True)
    print("Referência: logreg linear nas mesmas M arestas = ~0.714 (diag_edge_ladder)")

    _run_model(lambda: EdgeTemporalNet(N, src, dst, d=32, n_demo=1, mp_layers=0),
               TS, y, sex, tr, va, src, dst, N, device, epochs, lr, "EdgeTemporalNet (readout-média)")
    _run_model(lambda: EdgeNoWash(N, src, dst, d=32),
               TS, y, sex, tr, va, src, dst, N, device, epochs, lr, "CONTROLE EdgeNoWash (sem média)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", choices=list(_ROIS), default="cc200")
    ap.add_argument("--strategy", default="filt_global")
    ap.add_argument("--M", type=int, default=2000)
    ap.add_argument("--L", type=int, default=116)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--heldout", default="NYU")
    t0 = time.time()
    main(**vars(ap.parse_args()))
    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)
