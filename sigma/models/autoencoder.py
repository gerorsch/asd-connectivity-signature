"""Autoencoders para harmonização (método do paper Almuqhim & Saeed 2025).

Aprendem um latente comprimido da FC de forma NÃO-SUPERVISIONADA (sem rótulo de diagnóstico nem de
site) → representação usada como feature harmonizada. Leakage-free: treina nos sites de TREINO,
transforma treino+teste. Variantes: AE (básico), SAE (esparso, penalidade KL), DAE (denoising,
entrada corrompida), TAE (pesos amarrados).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class AutoencoderHarmonizer(nn.Module):
    def __init__(self, in_dim: int, latent_dim: int = 64, hidden: int = 256,
                 variant: str = "ae", sparse_target: float = 0.05, sparse_lambda: float = 1e-3,
                 noise: float = 0.1):
        super().__init__()
        if variant not in ("ae", "sae", "dae", "tae"):
            raise ValueError(f"variant inválida: {variant!r}")
        self.variant = variant
        self.sparse_target = sparse_target
        self.sparse_lambda = sparse_lambda
        self.noise = noise
        self.enc1 = nn.Linear(in_dim, hidden)
        self.enc2 = nn.Linear(hidden, latent_dim)
        if variant == "tae":                                  # decoder com pesos amarrados (transpostos)
            self.dec_b1 = nn.Parameter(torch.zeros(hidden))
            self.dec_b2 = nn.Parameter(torch.zeros(in_dim))
        else:
            self.dec1 = nn.Linear(latent_dim, hidden)
            self.dec2 = nn.Linear(hidden, in_dim)

    def encode(self, x):
        return torch.sigmoid(self.enc2(F.relu(self.enc1(x))))   # latente em [0,1] (p/ KL do SAE)

    def decode(self, z):
        if self.variant == "tae":
            h = F.relu(F.linear(z, self.enc2.weight.t(), self.dec_b1))
            return F.linear(h, self.enc1.weight.t(), self.dec_b2)
        return self.dec2(F.relu(self.dec1(z)))

    def forward(self, x):
        x_in = x + self.noise * torch.randn_like(x) if (self.variant == "dae" and self.training) else x
        z = self.encode(x_in)
        return self.decode(z), z

    def loss(self, x):
        recon, z = self.forward(x)
        l = F.mse_loss(recon, x)
        if self.variant == "sae":                              # penalidade de esparsidade (KL)
            rho_hat = z.mean(0).clamp(1e-6, 1 - 1e-6)
            rho = self.sparse_target
            kl = rho * torch.log(rho / rho_hat) + (1 - rho) * torch.log((1 - rho) / (1 - rho_hat))
            l = l + self.sparse_lambda * kl.sum()
        return l


def fit_transform_ae(X_train, X_all, variant="ae", latent_dim=64, hidden=256,
                     epochs=100, lr=1e-3, seed=0, device=None):
    """Treina o AE (não-supervisionado) no TREINO e retorna o latente de X_all (leakage-free)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    Xtr = torch.as_tensor(np.asarray(X_train, np.float32), device=device)
    ae = AutoencoderHarmonizer(X_train.shape[1], latent_dim=latent_dim, hidden=hidden,
                               variant=variant).to(device)
    opt = torch.optim.Adam(ae.parameters(), lr=lr, weight_decay=1e-5)
    ae.train()
    for _ in range(epochs):
        opt.zero_grad(); ae.loss(Xtr).backward(); opt.step()
    ae.eval()
    with torch.no_grad():
        Z = ae.encode(torch.as_tensor(np.asarray(X_all, np.float32), device=device)).cpu().numpy()
    return Z.astype(np.float32)
