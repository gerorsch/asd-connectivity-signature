"""PR-12 — Figuras finais (FigureTools): plano de perfilamento (PR-04), barras de ablação (PR-10),
glass-brain de atribuição (PR-11). Backend Agg (headless)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


class FigureTools:
    @staticmethod
    def profiling_plane(profile_df, path):
        """Plano (site-AUC × dx-AUC LOSO): quadrante bom = baixo-site / alto-diagnóstico."""
        fig, ax = plt.subplots(figsize=(5, 5))
        for fam, row in profile_df.iterrows():
            ax.scatter(row["site_auc"], row["loso_dx_auc"], s=80)
            ax.annotate(fam, (row["site_auc"], row["loso_dx_auc"]),
                        xytext=(4, 4), textcoords="offset points")
        ax.set_xlabel("site-AUC (vazamento) →")
        ax.set_ylabel("dx-AUC LOSO (valor) →")
        ax.set_title("Perfilamento site × diagnóstico")
        ax.axhline(0.5, ls=":", c="gray"); ax.axvline(0.5, ls=":", c="gray")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        return path

    @staticmethod
    def ablation_bars(results: Dict[str, float], path, ylabel="LOSO AUC"):
        fig, ax = plt.subplots(figsize=(6, 4))
        names = list(results.keys())
        ax.bar(names, [results[n] for n in names])
        ax.set_ylabel(ylabel); ax.set_ylim(0.4, max(0.8, max(results.values()) + 0.05))
        ax.tick_params(axis="x", rotation=30)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        return path

    @staticmethod
    def glass_brain(node_attr: np.ndarray, pos: np.ndarray, path):
        """Projeção axial (x,y) dos centroides, cor/tamanho ∝ atribuição (stand-in de glass brain)."""
        fig, ax = plt.subplots(figsize=(5, 4))
        attr = np.asarray(node_attr)
        sc = ax.scatter(pos[:, 0], pos[:, 1], c=attr, s=20 + 80 * (attr / (attr.max() + 1e-8)),
                        cmap="hot")
        fig.colorbar(sc, ax=ax, label="atribuição")
        ax.set_xlabel("x (MNI)"); ax.set_ylabel("y (MNI)"); ax.set_title("Atribuição por ROI")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=120, bbox_inches="tight")
        plt.close(fig)
        return path
