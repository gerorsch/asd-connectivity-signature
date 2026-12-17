"""Pré-teste decisivo: compressão latente (PCA = AE linear) ajuda o diagnóstico sob LOSO?

Se nenhuma dimensão latente bater a FC-completa (~0.76) sob LOSO, a informação diagnóstica já está
saturada no nível linear → um AE não-linear (e o adversarial por cima) dificilmente fura o teto.
PCA ajustado SÓ no treino do fold (leakage-free).
"""
from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

from sigma.eval.loso import loso_splits


class LatentSweepTools:
    def __init__(self, C: float = 1.0, seed: int = 0):
        self.C = C
        self.seed = seed

    def _pipe(self, n_comp):
        steps = [StandardScaler()]
        if n_comp is not None:
            steps.append(PCA(n_components=n_comp, random_state=self.seed))
        steps.append(LogisticRegression(max_iter=2000, C=self.C, class_weight="balanced"))
        return make_pipeline(*steps)

    def loso_dx(self, X, y, sites, n_comp):
        """dx-AUC LOSO com PCA(n_comp) leakage-free (n_comp=None → FC-completa)."""
        X = np.asarray(X, float); y = np.asarray(y); sites = np.asarray(sites)
        probs = np.zeros(len(y))
        for test_site, train_sites in loso_splits(sorted(set(sites))):
            tr = np.isin(sites, list(train_sites)); te = sites == test_site
            d = None if n_comp is None else min(n_comp, tr.sum() - 1, X.shape[1])
            pipe = self._pipe(d).fit(X[tr], y[tr])
            probs[te] = pipe.predict_proba(X[te])[:, 1]
        return float(roc_auc_score(y, probs)), probs

    def sweep(self, X, y, sites, dims):
        """{dim or 'full': (dx_auc, probs)} para cada dimensão latente + a FC-completa."""
        out = {"full": self.loso_dx(X, y, sites, None)}
        for d in dims:
            out[d] = self.loso_dx(X, y, sites, d)
        return out
