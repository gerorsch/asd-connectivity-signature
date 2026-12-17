"""
Published-method baselines under the SAME LOSO harness (PR-10).

Reimplementations (labeled as such; not the original code) of cross-site ASD methods, evaluated
on identical LOSO splits and written to the common store for paired tests vs MOSAIC-v2:

- `ae` — denoising autoencoder on static FC + logistic classifier on the latent
  (Almuqhim & Saeed 2025 family: an AE learns a more site-generalizable representation).

Remaining (larger, GPU; tracked as TODO): Cui et al. 2023 dynamic multi-site population GCN; a
Brain-Network-Transformer. See docs/PREREGISTRATION.md / PLAN.md.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from tools.baselines import static_fc
from tools.data_loader import GLOBAL_SITES
from tools.loso import assert_no_site_leakage, loso_splits
from tools.store import PredictionStore
from tools.windowed import WindowedABIDE


class FCAutoencoder(nn.Module):
    def __init__(self, dim: int, latent: int = 256, hidden: int = 512):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, latent))
        self.dec = nn.Sequential(nn.Linear(latent, hidden), nn.ReLU(), nn.Linear(hidden, dim))

    def forward(self, x):
        z = self.enc(x)
        return self.dec(z), z


def _train_ae(Xtr, device, seed, epochs=150, noise=0.1, latent=256):
    torch.manual_seed(seed)
    ae = FCAutoencoder(Xtr.shape[1], latent=latent).to(device)
    opt = torch.optim.AdamW(ae.parameters(), lr=1e-3, weight_decay=1e-5)
    X = torch.tensor(Xtr, dtype=torch.float32, device=device)
    ae.train()
    for _ in range(epochs):
        opt.zero_grad()
        rec, _ = ae(X + noise * torch.randn_like(X))   # denoising objective
        loss = nn.functional.mse_loss(rec, X)
        loss.backward(); opt.step()
    return ae


def run_ae_baseline(abide_root, store: PredictionStore, seeds=(42, 1337, 2025, 7, 99),
                    sites=None, num_rois=116, epochs=150, latent=256, device=None):
    """Autoencoder + logistic baseline, LOSO over sites x seeds, into the store (tag 'ae')."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sites = list(sites or GLOBAL_SITES)
    ds = WindowedABIDE(abide_root, sites, window_len=10_000, stride=10_000)
    X = static_fc(ds.samples, num_rois)
    y = np.asarray(ds.sample_labels, dtype=np.int64)
    site = np.asarray([GLOBAL_SITES[i] for i in ds.sample_site_ids])
    fids = np.asarray(ds.sample_file_ids)

    for test_site, train_sites in loso_splits(sites):
        assert_no_site_leakage(train_sites, test_site)
        tr, te = site != test_site, site == test_site
        if te.sum() == 0 or len(np.unique(y[te])) < 2:
            continue
        for seed in seeds:
            scaler = StandardScaler().fit(X[tr])
            Xtr, Xte = scaler.transform(X[tr]), scaler.transform(X[te])
            ae = _train_ae(Xtr, device, seed, epochs=epochs, latent=latent)
            ae.eval()
            with torch.no_grad():
                Ztr = ae.enc(torch.tensor(Xtr, dtype=torch.float32, device=device)).cpu().numpy()
                Zte = ae.enc(torch.tensor(Xte, dtype=torch.float32, device=device)).cpu().numpy()
            clf = LogisticRegression(max_iter=500, random_state=seed).fit(Ztr, y[tr])
            prob = clf.predict_proba(Zte)[:, 1]
            store.append("ae", test_site, seed, fids[te].tolist(), prob.tolist(), y[te].tolist())
        print(f"[ae] {test_site} done -> store", flush=True)


def _pheno(metas):
    rows = []
    for m in metas:
        age = m.get("age")
        age = float(age) if isinstance(age, (int, float)) else 0.0
        rows.append([age, 1.0 if m.get("sex") == "M" else 0.0])
    p = np.asarray(rows, dtype=np.float32)
    if p[:, 0].std() > 0:
        p[:, 0] = (p[:, 0] - p[:, 0].mean()) / p[:, 0].std()
    return p


def _fc_matrices(samples, num_rois):
    out = []
    with np.errstate(invalid="ignore", divide="ignore"):
        for s in samples:
            out.append(np.nan_to_num(np.corrcoef(s), nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32))
    return np.stack(out)


def run_popgcn_baseline(abide_root, store, seeds=(42, 1337, 2025, 7, 99), sites=None,
                        num_rois=116, epochs=200, topk=10, hidden=64, device=None):
    """Transductive subject-graph GCN (Parisot/Cui family), LOSO into the store (tag 'popgcn')."""
    from sklearn.preprocessing import StandardScaler
    from models.sota_models import PopulationGCN, build_population_adj, normalize_adj

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sites = list(sites or GLOBAL_SITES)
    ds = WindowedABIDE(abide_root, sites, window_len=10_000, stride=10_000)
    X = static_fc(ds.samples, num_rois)
    y = np.asarray(ds.sample_labels, dtype=np.int64)
    site = np.asarray([GLOBAL_SITES[i] for i in ds.sample_site_ids])
    fids = np.asarray(ds.sample_file_ids)
    pheno = _pheno(ds.sample_meta)

    for test_site, train_sites in loso_splits(sites):
        assert_no_site_leakage(train_sites, test_site)
        tr, te = np.where(site != test_site)[0], np.where(site == test_site)[0]
        if len(te) == 0 or len(np.unique(y[te])) < 2:
            continue
        for seed in seeds:
            torch.manual_seed(seed)
            scaler = StandardScaler().fit(X[tr])          # fit on train -> no scale leakage
            Xt = torch.tensor(scaler.transform(X), dtype=torch.float32, device=device)
            pt = torch.tensor(pheno, dtype=torch.float32, device=device)
            adjn = normalize_adj(build_population_adj(Xt, pt, topk=topk))
            yt = torch.tensor(y, device=device)
            tr_t = torch.tensor(tr, device=device)
            model = PopulationGCN(X.shape[1], hidden=hidden).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=5e-4)
            model.train()
            for _ in range(epochs):
                opt.zero_grad()
                out = model(Xt, adjn)
                loss = nn.functional.cross_entropy(out[tr_t], yt[tr_t])
                loss.backward(); opt.step()
            model.eval()
            with torch.no_grad():
                prob = torch.softmax(model(Xt, adjn), 1)[te, 1].cpu().numpy()
            store.append("popgcn", test_site, seed, fids[te].tolist(), prob.tolist(), y[te].tolist())
        print(f"[popgcn] {test_site} done -> store", flush=True)


def run_bnt_baseline(abide_root, store, seeds=(42, 1337, 2025, 7, 99), sites=None,
                     num_rois=116, epochs=50, batch_size=16, device=None):
    """Brain-Network-Transformer over ROI tokens on static FC, LOSO into the store (tag 'bnt')."""
    from models.sota_models import BrainNetTransformer

    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sites = list(sites or GLOBAL_SITES)
    ds = WindowedABIDE(abide_root, sites, window_len=10_000, stride=10_000)
    FC = _fc_matrices(ds.samples, num_rois)
    y = np.asarray(ds.sample_labels, dtype=np.int64)
    site = np.asarray([GLOBAL_SITES[i] for i in ds.sample_site_ids])
    fids = np.asarray(ds.sample_file_ids)

    for test_site, train_sites in loso_splits(sites):
        assert_no_site_leakage(train_sites, test_site)
        tr, te = np.where(site != test_site)[0], np.where(site == test_site)[0]
        if len(te) == 0 or len(np.unique(y[te])) < 2:
            continue
        for seed in seeds:
            torch.manual_seed(seed)
            model = BrainNetTransformer(num_rois).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
            Xtr = torch.tensor(FC[tr], dtype=torch.float32, device=device)
            ytr = torch.tensor(y[tr], device=device)
            model.train()
            for _ in range(epochs):
                perm = torch.randperm(len(tr), device=device)
                for b in range(0, len(tr), batch_size):
                    idx = perm[b:b + batch_size]
                    opt.zero_grad()
                    loss = nn.functional.cross_entropy(model(Xtr[idx]), ytr[idx])
                    loss.backward(); opt.step()
            model.eval()
            with torch.no_grad():
                Xte = torch.tensor(FC[te], dtype=torch.float32, device=device)
                prob = torch.softmax(model(Xte), 1)[:, 1].cpu().numpy()
            store.append("bnt", test_site, seed, fids[te].tolist(), prob.tolist(), y[te].tolist())
        print(f"[bnt] {test_site} done -> store", flush=True)
