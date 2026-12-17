"""PR-03 — Features de conectividade funcional (FcFeatureTools), APENAS como baseline de comparação.

REGRA SIGMA: FC nunca constrói aresta (reimporta viés de site). Existe só como substrato de
baseline (linear/FC-GNN) para provar que o ganho do SIGMA vem das features intra-ROI + scaffold
geométrico, não da FC.
"""
from __future__ import annotations

import numpy as np


class FcFeatureTools:
    """Matriz de FC de Pearson por sujeito e sua vetorização (triângulo superior)."""

    def __init__(self, kind: str = "correlation"):
        self.kind = kind

    def fc_matrix(self, ts: np.ndarray) -> np.ndarray:
        """ts (T, N) → FC (N, N) via ConnectivityMeasure do nilearn."""
        from nilearn.connectome import ConnectivityMeasure
        cm = ConnectivityMeasure(kind=self.kind, standardize="zscore_sample")
        fc = cm.fit_transform([np.asarray(ts, dtype=float)])[0]
        return np.nan_to_num(fc, nan=0.0).astype(np.float32)

    @staticmethod
    def vectorize(fc: np.ndarray) -> np.ndarray:
        """Triângulo superior (sem diagonal) → vetor (N*(N-1)/2,)."""
        N = fc.shape[0]
        iu = np.triu_indices(N, k=1)
        return fc[iu].astype(np.float32)

    def extract(self, ts: np.ndarray) -> np.ndarray:
        """ts (S, T, N) → (S, N*(N-1)/2)."""
        S, T, N = ts.shape
        return np.stack([self.vectorize(self.fc_matrix(ts[s])) for s in range(S)])
