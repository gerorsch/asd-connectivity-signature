"""Teste da ideia do George — denoiser CNN1D auto-supervisionado → FC limpa → logreg LOSO vs FC crua.

Triagem: treina o denoiser UMA vez, não-supervisionado (corrupção→reconstrução), em janelas de L; infere
na série completa; recomputa a FC de Pearson; compara logreg LOSO da FC-limpa vs FC-crua (0.724).
"""
from __future__ import annotations

import json
import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from sigma import config
from sigma.eval.loso import loso_splits
from sigma.experiments.roiseries import load_roiseries
from sigma.models.conv_denoiser import Conv1dDenoiser

_ROIS = {"cc200": ("rois_cc200", "_rois_cc200.1D"), "cc400": ("rois_cc400", "_rois_cc400.1D")}


def _fc_vec(ts):
    R = ts.shape[1]
    c = np.nan_to_num(np.corrcoef(ts.T))
    return c[np.triu_indices(R, k=1)].astype(np.float32)


def _loso_logreg(X, y, sites, C=0.01):
    fa, allp, ally = [], [], []
    for test_site, train_sites in loso_splits(sorted(set(sites))):
        tr = np.where(np.isin(sites, train_sites))[0]; te = np.where(sites == test_site)[0]
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(C=C, max_iter=2000).fit(sc.transform(X[tr]), y[tr])
        p = clf.predict_proba(sc.transform(X[te]))[:, 1]
        fa.append(roc_auc_score(y[te], p) if len(set(y[te])) > 1 else np.nan)
        allp.extend(p); ally.extend(y[te])
    allp, ally = np.array(allp), np.array(ally)
    return dict(mean_fold=float(np.nanmean(fa)), pooled=float(roc_auc_score(ally, allp)),
                acc=float(accuracy_score(ally, (allp >= 0.5).astype(int))))


def _train_denoiser(ts_list, R, device, L=116, epochs=40, lr=1e-3, sigma=0.3, batch=32, seed=42):
    """Treina o denoiser não-supervisionado: janela L aleatória por sujeito, corrompe → reconstrói."""
    config.setup_determinism(seed)
    # normaliza cada série (z-score por ROI) p/ a reconstrução ser bem-condicionada
    norm = []
    for ts in ts_list:
        m, s = ts.mean(0), ts.std(0) + 1e-6
        norm.append(((ts - m) / s).astype(np.float32))
    model = Conv1dDenoiser(R).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    idx = np.arange(len(norm)); rng = np.random.default_rng(seed)
    for ep in range(epochs):
        rng.shuffle(idx); tot = 0.0
        for i0 in range(0, len(idx), batch):
            bb = idx[i0:i0 + batch]
            xs = []
            for j in bb:
                t = norm[j]
                st = 0 if t.shape[0] <= L else int(rng.integers(0, t.shape[0] - L))
                w = t[st:st + L]
                if w.shape[0] < L:
                    w = np.pad(w, ((0, L - w.shape[0]), (0, 0)))
                xs.append(w.T)                                   # (R, L)
            x = torch.tensor(np.stack(xs), device=device)        # (B, R, L)
            xc = x + sigma * torch.randn_like(x)                 # corrompe
            opt.zero_grad()
            loss = ((model(xc) - x) ** 2).mean()
            loss.backward(); opt.step(); tot += loss.item()
        if ep % 10 == 0:
            print(f"  [denoiser] ep{ep} mse={tot/max(1,len(idx)//batch):.4f}", flush=True)
    return model, norm


@torch.no_grad()
def _denoise_all(model, norm, device):
    model.eval(); out = []
    for t in norm:
        x = torch.tensor(t.T[None], device=device)               # (1,R,T)
        out.append(model(x)[0].cpu().numpy().T)                   # (T,R)
    return out


def run(atlas="cc200", strategy="filt_global", epochs=40, sigma=0.3, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    sub, suffix = _ROIS[atlas]
    data = load_roiseries(str(config.DATA_ROOT / "ABIDE_I" / "cpac" / strategy / sub),
                          str(config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv"),
                          suffix, fd_thresh=config.FD_THRESH)
    y, sites, ts = data["y"], data["sites"], data["ts"]
    R = ts[0].shape[1]
    print(f"[setup] {atlas}: {len(y)} sujeitos · R={R} · sigma={sigma}", flush=True)

    X_raw = np.stack([_fc_vec(t) for t in ts])
    raw = _loso_logreg(X_raw, y, sites)
    print(f"[FC crua]    mean-fold={raw['mean_fold']:.3f} pooled={raw['pooled']:.3f} acc={raw['acc']:.3f}", flush=True)

    t0 = time.time()
    model, norm = _train_denoiser(ts, R, device, epochs=epochs, sigma=sigma)
    den = _denoise_all(model, norm, device)
    X_den = np.stack([_fc_vec(t) for t in den])
    clean = _loso_logreg(X_den, y, sites)
    print(f"[FC limpa]   mean-fold={clean['mean_fold']:.3f} pooled={clean['pooled']:.3f} acc={clean['acc']:.3f}"
          f"  ({time.time()-t0:.0f}s)", flush=True)

    d = clean["pooled"] - raw["pooled"]
    print(f"\n[{atlas}] FC-limpa − FC-crua (pooled) = {d:+.3f}  → "
          f"{'DENOISER AJUDA' if d > 0.01 else ('neutro' if abs(d) <= 0.01 else 'PIORA')}", flush=True)
    (config.OUTPUTS / f"denoiser_{atlas}_{strategy}.json").write_text(
        json.dumps({"raw": raw, "clean": clean, "sigma": sigma, "epochs": epochs}, indent=2))
    return dict(raw=raw, clean=clean)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", choices=list(_ROIS), default="cc200")
    ap.add_argument("--strategy", default="filt_global")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--sigma", type=float, default=0.3)
    t0 = time.time()
    run(**{k: v for k, v in vars(ap.parse_args()).items()})
    print(f"[done] {time.time()-t0:.0f}s", flush=True)
