"""Figuras conceituais do TCC, geradas de DADOS REAIS (não desenhos à mão):
  - fig_bold_to_connectome: BOLD → séries por região → matriz de correlação → grafo (1 sujeito).
  - fig_abide_samples: matrizes de FC médias de 5 sites ABIDE lado a lado (variabilidade entre sites).

Rodar: python sigma/figures/make_concept_figs.py
"""
from __future__ import annotations

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

from sigma import config
from sigma.experiments.roiseries import load_roiseries

mpl.rcParams.update({
    "figure.dpi": 120, "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
    "axes.titleweight": "semibold",
})
OUT = config.OUTPUTS
ROIS = str(config.DATA_ROOT / "ABIDE_I" / "cpac" / "filt_global" / "rois_cc200")
PHENO = str(config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv")


def _fc(ts):
    c = np.nan_to_num(np.corrcoef(ts.T))
    np.fill_diagonal(c, 0.0)
    return c


def fig_bold_to_connectome(d):
    """4 passos do pipeline, de um sujeito real (o de série mais longa, p/ visual)."""
    i = int(np.argmax([t.shape[0] for t in d["ts"]]))
    ts = d["ts"][i]                                    # (T, 200)
    T, R = ts.shape
    fc = _fc(ts)
    fig, axes = plt.subplots(1, 4, figsize=(13.5, 3.4))
    fig.suptitle("From the BOLD signal to the functional connectome",
                 x=0.012, ha="left", fontsize=13.5, fontweight="semibold")

    # (1) BOLD bruto — algumas séries
    ax = axes[0]
    rng = np.random.default_rng(0)
    sel = np.sort(rng.choice(R, 5, replace=False))
    tt = np.arange(min(T, 120))
    for j, r in enumerate(sel):
        s = (ts[tt, r] - ts[tt, r].mean()) / (ts[tt, r].std() + 1e-8)
        ax.plot(tt, s + j * 3.2, lw=0.8, color="#3d5a80")
    ax.set_title("(1) BOLD time series", loc="left")
    ax.set_xlabel("time (volumes)"); ax.set_yticks([]); ax.set_ylabel("regions")
    ax.spines[["top", "right", "left"]].set_visible(False)

    # (2) séries por região (parcelamento) — mesma coisa, rotulada como ROI-averaged
    ax = axes[1]
    for j, r in enumerate(sel):
        s = (ts[tt, r] - ts[tt, r].mean()) / (ts[tt, r].std() + 1e-8)
        ax.plot(tt, s + j * 3.2, lw=0.9, color="#e07a5f")
    ax.set_title("(2) Region-averaged\n(CC200 parcellation)", loc="left")
    ax.set_xlabel("time (volumes)"); ax.set_yticks([])
    ax.spines[["top", "right", "left"]].set_visible(False)

    # (3) matriz de correlação
    ax = axes[2]
    im = ax.imshow(fc, cmap="RdBu_r", vmin=-0.8, vmax=0.8, interpolation="nearest")
    ax.set_title("(3) Correlation matrix\n(200 $\\times$ 200)", loc="left")
    ax.set_xticks([]); ax.set_yticks([])
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).set_label("Pearson $r$", fontsize=8)

    # (4) grafo — nós num círculo, arestas mais fortes
    ax = axes[3]
    n = 40                                             # subamostra de nós p/ legibilidade
    idx = np.linspace(0, R - 1, n).astype(int)
    sub = fc[np.ix_(idx, idx)]
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    xs, ys = np.cos(ang), np.sin(ang)
    thr = np.percentile(np.abs(sub[np.triu_indices(n, 1)]), 92)
    for a in range(n):
        for b in range(a + 1, n):
            w = sub[a, b]
            if abs(w) >= thr:
                ax.plot([xs[a], xs[b]], [ys[a], ys[b]], lw=0.6, alpha=0.5,
                        color="#b0413e" if w > 0 else "#3a6ea5")
    ax.scatter(xs, ys, s=28, color="#1a1a1a", zorder=3)
    ax.set_title("(4) Functional\nconnectome graph", loc="left")
    ax.set_aspect("equal"); ax.axis("off")

    fig.subplots_adjust(top=0.80, bottom=0.14, left=0.03, right=0.98, wspace=0.28)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_bold_to_connectome.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"[bold->connectome] sujeito {d['fids'][i]} (T={T}) · salvo", flush=True)


SYS = ["Subcort", "Vis", "SomMot", "DorsAtt", "Sal", "Limbic", "CEN", "DMN"]


def _net8(meanfc, yeo):
    """Reduz FC 200x200 média à matriz 8x8 rede x rede (média das arestas por par)."""
    R = meanfc.shape[0]
    iu = np.triu_indices(R, 1)
    a, b = yeo[iu[0]], yeo[iu[1]]
    v = meanfc[iu]
    M = np.zeros((8, 8)); C = np.zeros((8, 8))
    np.add.at(M, (a, b), v); np.add.at(M, (b, a), v)
    np.add.at(C, (a, b), 1.0); np.add.at(C, (b, a), 1.0)
    return np.divide(M, C, out=np.zeros_like(M), where=C > 0)


def fig_abide_samples(d, sites_show=("NYU", "PITT", "UM_1", "USM", "KKI")):
    """FC média por site reduzida a 8x8 redes Yeo (5 sites) — variabilidade entre sites."""
    from sigma._reuse import ensure_reuse_on_path
    ensure_reuse_on_path()
    from tools.atlas_coords import build_yeo_for_atlas
    yeo = build_yeo_for_atlas("cc200", n_networks=7).astype(int)
    sites = d["sites"]
    mats = []
    for s in sites_show:
        idx = np.where(sites == s)[0]
        meanfc = np.mean([_fc(d["ts"][k]) for k in idx], axis=0)
        mats.append((s, len(idx), _net8(meanfc, yeo)))
    fig, axes = plt.subplots(1, len(mats), figsize=(2.7 * len(mats), 3.2))
    fig.suptitle("Between-site variability in ABIDE: group-average network connectivity",
                 x=0.012, ha="left", fontsize=12.5, fontweight="semibold")
    for k, (ax, (s, n, m)) in enumerate(zip(axes, mats)):
        im = ax.imshow(m, cmap="RdBu_r", vmin=-0.4, vmax=0.4, interpolation="nearest")
        ax.set_title(f"{s.replace('_', '-')}\n($n={n}$)", fontsize=10)
        ax.set_xticks(range(8)); ax.set_yticks(range(8))
        ax.set_xticklabels(SYS, rotation=90, fontsize=6)
        ax.set_yticklabels(SYS if k == 0 else [""] * 8, fontsize=6)
    fig.colorbar(im, ax=axes, fraction=0.015, pad=0.02).set_label("mean Pearson $r$", fontsize=8)
    fig.subplots_adjust(top=0.82, bottom=0.16, left=0.06, right=0.92)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_abide_samples.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"[abide_samples] sites {[m[0] for m in mats]} (8x8 Yeo) · salvo", flush=True)


def main():
    d = load_roiseries(ROIS, PHENO, "_rois_cc200.1D", fd_thresh=config.FD_THRESH)
    fig_bold_to_connectome(d)
    fig_abide_samples(d)


if __name__ == "__main__":
    main()
