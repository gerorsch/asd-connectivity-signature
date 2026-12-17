"""
Spatiotemporal biomarkers (PR-12).

Post-hoc, CPU-only. For each subject we form a diagnostic FC signature by weighting each window's
connectivity by its MIL attention gamma (the TEMPORAL axis: which dynamic states matter) and
summing -> a per-subject N x N signature (the SPATIAL axis: which ROI connections). We then
contrast ASD vs TD per connection (Mann-Whitney + BH-FDR), map the significant connections to AAL
ROIs / functional networks (tools.atlas), test network enrichment, and plot the difference
connectome. Because the model is trained site-invariantly (PR-04/site-invariance), the surfaced
connections reflect disease rather than scanner.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

from tools.atlas import module_assignment
from tools.stats import benjamini_hochberg


def subject_signatures(model, loader, device) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """gamma-weighted FC signature per subject. Returns (sigs (S,N,N), labels (S,), file_ids)."""
    import torch

    model.eval()
    sigs, labels, fids = [], [], []
    with torch.no_grad():
        for corr, mask, y, _sites, metas in loader:
            corr_d, mask_d = corr.to(device), mask.to(device)
            _, aux = model(corr_d, mask_d)
            gamma = aux["gamma"]                       # (B, K), 0 on padded windows
            w = gamma.unsqueeze(-1).unsqueeze(-1)       # (B, K, 1, 1)
            sig = (w * corr_d).sum(dim=1)               # (B, N, N) temporal aggregation
            for b in range(corr.size(0)):
                sigs.append(sig[b].cpu().numpy())
                labels.append(int(y[b]))
                fids.append(metas[b]["file_id"])
    return np.stack(sigs), np.asarray(labels), fids


def group_contrast(sigs: np.ndarray, labels: np.ndarray):
    """ASD-vs-TD per-connection contrast. Returns dict with diff matrix, edges, p, q, reject."""
    from scipy.stats import mannwhitneyu

    asd, td = sigs[labels == 1], sigs[labels == 0]
    diff = asd.mean(0) - td.mean(0)                    # (N, N)
    N = sigs.shape[1]
    iu = np.triu_indices(N, k=1)
    pvals = np.ones(len(iu[0]))
    for e, (i, j) in enumerate(zip(*iu)):
        a, t = asd[:, i, j], td[:, i, j]
        if np.ptp(a) == 0 and np.ptp(t) == 0:
            continue
        try:
            pvals[e] = mannwhitneyu(a, t, alternative="two-sided").pvalue
        except ValueError:
            pvals[e] = 1.0
    reject, q = benjamini_hochberg(pvals)
    return {"diff": diff, "edges": iu, "pvals": pvals, "qvals": np.asarray(q),
            "reject": np.asarray(reject)}


def top_connections(contrast, names=None, n=20) -> List[Dict]:
    """Top-n significant ROI-pairs by |effect|, annotated with AAL names + networks."""
    if names is None:
        _, names, _ = module_assignment()
    mods, _, nets = module_assignment()
    iu = contrast["edges"]
    order = np.argsort(-np.abs(contrast["diff"][iu]))
    out = []
    for e in order:
        if not contrast["reject"][e]:
            continue
        i, j = iu[0][e], iu[1][e]
        out.append({
            "roi_i": names[i], "roi_j": names[j],
            "net_i": nets[mods[i]], "net_j": nets[mods[j]],
            "delta": float(contrast["diff"][i, j]), "q": float(contrast["qvals"][e]),
        })
        if len(out) >= n:
            break
    return out


def network_enrichment(contrast) -> List[Dict]:
    """Observed/expected ratio of significant edges per network-pair (which circuits differ)."""
    mods, _, nets = module_assignment()
    iu = contrast["edges"]
    sig = contrast["reject"]
    M = len(nets)
    obs = np.zeros((M, M)); tot = np.zeros((M, M))
    for e, (i, j) in enumerate(zip(*iu)):
        a, b = sorted((mods[i], mods[j]))
        tot[a, b] += 1
        if sig[e]:
            obs[a, b] += 1
    n_sig, n_tot = sig.sum(), len(sig)
    base = n_sig / max(n_tot, 1)
    rows = []
    for a in range(M):
        for b in range(a, M):
            if tot[a, b] == 0:
                continue
            frac = obs[a, b] / tot[a, b]
            rows.append({"net_a": nets[a], "net_b": nets[b],
                         "n_sig": int(obs[a, b]), "n_tot": int(tot[a, b]),
                         "enrichment": float(frac / base) if base > 0 else 0.0})
    return sorted(rows, key=lambda r: -r["enrichment"])


def plot_diff_connectome(contrast, path: str, title: str = "ASD - TD FC signature"):
    """Save a heatmap of the ASD-vs-TD difference connectome (significant edges only)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    diff = contrast["diff"].copy()
    N = diff.shape[0]
    sigmat = np.zeros((N, N), dtype=bool)
    iu = contrast["edges"]
    sigmat[iu] = contrast["reject"]
    sigmat |= sigmat.T
    masked = np.where(sigmat, diff, np.nan)
    vmax = np.nanmax(np.abs(masked)) if np.isfinite(masked).any() else 1.0
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(masked, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax.set_title(title); ax.set_xlabel("ROI"); ax.set_ylabel("ROI")
    fig.colorbar(im, ax=ax, label="Δ connectivity (ASD−TD)")
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)
    return path
