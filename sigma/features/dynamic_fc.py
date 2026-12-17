"""FC dinâmica (sliding-window) — testa o ramo TEMPORAL no sentido que funcionou no MOSAIC
(temporal sobre FC de janelas, NÃO sobre BOLD bruto que falhou no asd-loso).

dFC = variabilidade da conectividade ao longo do tempo (não-estacionariedade do rs-fMRI em ASD).
Feature canônica: desvio-padrão de cada aresta de FC entre janelas. Comparada à FC estática (média).
"""
from __future__ import annotations

import numpy as np

from sigma.features.fc import FcFeatureTools


class DynamicFcFeatureTools:
    def __init__(self, win: int = 40, step: int = 20, kind: str = "correlation"):
        self.win = win
        self.step = step
        self.fc = FcFeatureTools(kind=kind)

    def _window_bounds(self, T: int):
        if T <= self.win:
            return [(0, T)]
        bounds = [(s, s + self.win) for s in range(0, T - self.win + 1, self.step)]
        return bounds or [(0, T)]

    def windowed_fc(self, ts: np.ndarray) -> np.ndarray:
        """ts (T, N) → (W, N, N) FC por janela."""
        T = ts.shape[0]
        return np.stack([self.fc.fc_matrix(ts[a:b]) for a, b in self._window_bounds(T)])

    def _vec_windows(self, ts: np.ndarray) -> np.ndarray:
        """(W, vec) — triângulo superior por janela."""
        return np.stack([self.fc.vectorize(w) for w in self.windowed_fc(ts)])

    def dfc_std(self, ts: np.ndarray) -> np.ndarray:
        """Desvio-padrão de cada aresta entre janelas (variabilidade dinâmica). (vec,)."""
        v = self._vec_windows(ts)
        return v.std(axis=0).astype(np.float32) if v.shape[0] > 1 else np.zeros(v.shape[1], np.float32)

    def dfc_mean(self, ts: np.ndarray) -> np.ndarray:
        """Média das arestas entre janelas (~FC estática). (vec,)."""
        return self._vec_windows(ts).mean(axis=0).astype(np.float32)

    def extract(self, ts_list, feature: str = "dfc_std") -> np.ndarray:
        """ts_list → (S, vec). feature ∈ {dfc_std, dfc_mean}."""
        fn = {"dfc_std": self.dfc_std, "dfc_mean": self.dfc_mean}[feature]
        return np.stack([fn(ts) for ts in ts_list])
