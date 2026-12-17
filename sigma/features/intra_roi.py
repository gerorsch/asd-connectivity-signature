"""PR-02 — Extratores intra-ROI por família (IntraRoiFeatureTools).

A separação em duas famílias é o que decide a site-invariância (testado no GATE 1, PR-04):

- FORMA/COMPLEXIDADE (candidata a INVARIANTE, adimensional): computada sobre o sinal **z-scorizado**
  (remove média e escala → invariante a ganho/offset do scanner por construção). Inclui slope 1/f
  aperiódico (fooof), Hurst via DFA (nolds), sample entropy (antropy) e o subset de
  autocorrelação/escala do catch22 (pycatch22), excluindo as features de histograma/outlier
  (localização/spread).
- AMPLITUDE/ESCALA (SUSPEITA de viés de site): computada sobre o sinal CRU. ALFF (bandpower
  0.01–0.1 Hz), variância e média do BOLD.

Saída por família: (S, N, F_familia).
"""
from __future__ import annotations

from typing import List

import numpy as np

# catch22 sensíveis a localização/spread → excluídas da família FORMA (plano PR-02).
_CATCH22_EXCLUDE = {
    "DN_HistogramMode_5", "DN_HistogramMode_10",
    "DN_OutlierInclude_p_001_mdrmd", "DN_OutlierInclude_n_001_mdrmd",
}
_EPS = 1e-8


class IntraRoiFeatureTools:
    """Extrai features intra-ROI separadas em famílias FORMA e AMPLITUDE."""

    def __init__(self, tr: float = 2.0, fmin: float = 0.01, fmax: float = 0.1):
        self.tr = tr
        self.fs = 1.0 / tr
        self.fmin = fmin
        self.fmax = fmax
        self._c22_names: List[str] | None = None
        self._c22_keep: List[int] | None = None

    # ── util ─────────────────────────────────────────────────────────────────
    @staticmethod
    def _zscore(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        sd = x.std()
        if sd < _EPS:
            return np.zeros_like(x)          # ROI degenerada (constante)
        return (x - x.mean()) / sd

    def _is_degenerate(self, x: np.ndarray) -> bool:
        return np.asarray(x, dtype=float).std() < _EPS

    # ── FORMA (no sinal z-scorizado) ─────────────────────────────────────────
    def aperiodic_slope(self, x: np.ndarray) -> float:
        """Expoente aperiódico 1/f (fooof). Invariante a escala (escala só desloca o offset)."""
        z = self._zscore(x)
        if self._is_degenerate(x):
            return 0.0
        from scipy.signal import welch
        from fooof import FOOOF
        f, p = welch(z, fs=self.fs, nperseg=min(128, len(z)))
        m = f > 0
        try:
            fm = FOOOF(verbose=False, aperiodic_mode="fixed")
            fm.fit(f[m], p[m])
            return float(fm.aperiodic_params_[-1])   # exponent
        except Exception:
            return 0.0

    def hurst_dfa(self, x: np.ndarray) -> float:
        """Expoente de Hurst via DFA (nolds). Invariante a escala."""
        if self._is_degenerate(x):
            return 0.0
        import nolds
        z = self._zscore(x)
        try:
            return float(nolds.dfa(z))
        except Exception:
            return 0.0

    def sample_entropy(self, x: np.ndarray) -> float:
        """Sample entropy (antropy). Constante → 0 (mínima)."""
        if self._is_degenerate(x):
            return 0.0
        import antropy
        z = self._zscore(x)
        try:
            v = float(antropy.sample_entropy(z))
        except Exception:
            return 0.0
        return v if np.isfinite(v) else 0.0

    def _catch22_meta(self):
        if self._c22_names is None:
            import pycatch22
            names = pycatch22.catch22_all(np.arange(64.0))["names"]
            self._c22_names = [n for n in names if n not in _CATCH22_EXCLUDE]
            self._c22_keep = [i for i, n in enumerate(names) if n not in _CATCH22_EXCLUDE]
        return self._c22_names, self._c22_keep

    def catch22_subset(self, x: np.ndarray) -> np.ndarray:
        """Subset de autocorrelação/escala do catch22 (sobre sinal z-scorizado)."""
        _, keep = self._catch22_meta()
        if self._is_degenerate(x):
            return np.zeros(len(keep), dtype=np.float32)
        import pycatch22
        z = self._zscore(x).tolist()
        vals = np.asarray(pycatch22.catch22_all(z)["values"], dtype=np.float32)
        out = vals[keep]
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)

    def shape_names(self) -> List[str]:
        names, _ = self._catch22_meta()
        return ["aperiodic_slope", "hurst_dfa", "sample_entropy"] + list(names)

    def shape_vector(self, x: np.ndarray) -> np.ndarray:
        """Vetor FORMA (adimensional) de uma série 1D."""
        scalars = np.array([self.aperiodic_slope(x), self.hurst_dfa(x),
                            self.sample_entropy(x)], dtype=np.float32)
        return np.concatenate([scalars, self.catch22_subset(x)])

    # ── AMPLITUDE (no sinal cru) ─────────────────────────────────────────────
    def alff(self, x: np.ndarray) -> float:
        """Amplitude de flutuações de baixa frequência (0.01–0.1 Hz). Sensível a escala."""
        from scipy.signal import welch
        x = np.asarray(x, dtype=float)
        f, p = welch(x, fs=self.fs, nperseg=min(128, len(x)))
        band = (f >= self.fmin) & (f <= self.fmax)
        if not band.any():
            return 0.0
        return float(np.sqrt(np.trapezoid(p[band], f[band])))

    def amplitude_names(self) -> List[str]:
        return ["alff", "variance", "mean"]

    def amplitude_vector(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        return np.array([self.alff(x), x.var(), x.mean()], dtype=np.float32)

    # ── Extração em lote ─────────────────────────────────────────────────────
    def extract(self, ts: np.ndarray, family: str) -> np.ndarray:
        """ts (S, T, N) → features (S, N, F) para a família escolhida ('shape' | 'amplitude')."""
        fn = self.shape_vector if family == "shape" else self.amplitude_vector
        if family not in ("shape", "amplitude"):
            raise ValueError(f"family deve ser 'shape' ou 'amplitude', recebido {family!r}")
        S, T, N = ts.shape
        out = [[fn(ts[s, :, n]) for n in range(N)] for s in range(S)]
        return np.asarray(out, dtype=np.float32)   # (S, N, F)
