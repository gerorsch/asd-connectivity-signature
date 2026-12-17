"""FC em espaço tangente (Riemanniano) — o substrato de conectividade mais consistente para
classificação (Dadi 2019, Pervaiz 2020). Leakage-free: a média de referência (Fréchet) é ajustada
SÓ no treino do fold; teste é projetado nessa referência.

Covariância com shrinkage (LedoitWolf): muitos sujeitos do ABIDE têm T<N (covariância rank-deficiente)
→ shrinkage garante SPD para o log matricial do tangente.
"""
from __future__ import annotations

import numpy as np


class TangentFcTools:
    def __init__(self):
        from nilearn.connectome import ConnectivityMeasure
        from sklearn.covariance import LedoitWolf
        self._CM = ConnectivityMeasure
        self._cov = LedoitWolf
        self._cm = None

    def fit(self, ts_train):
        """Ajusta a referência tangente nas séries de TREINO (lista de (T, N))."""
        self._cm = self._CM(kind="tangent", cov_estimator=self._cov(), vectorize=True)
        self._cm.fit(list(ts_train))
        return self

    def transform(self, ts_list) -> np.ndarray:
        """Projeta séries no espaço tangente ajustado → (S, n_edges)."""
        if self._cm is None:
            raise RuntimeError("chame fit(ts_train) antes de transform")
        return np.asarray(self._cm.transform(list(ts_list)), dtype=np.float32)

    def fit_transform_loso(self, ts_train, ts_test):
        """Conveniência leakage-free: ajusta no treino, projeta treino e teste."""
        self.fit(ts_train)
        return self.transform(ts_train), self.transform(ts_test)
