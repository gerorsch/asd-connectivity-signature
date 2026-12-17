"""PR-04 — Perfilamento site-vs-diagnóstico (ProfileTools) ⟶ GATE 1.

Análogo do QC-FC com SITE como nuisance. Para cada família de feature mede:
  - site-AUC (VAZAMENTO): classificador linear prevendo o site (OvR macro) em CV interno.
  - dx-AUC LOSO (VALOR invariante): logreg prevendo diagnóstico sob LOSO (pooled).
Plota as famílias no plano (site-AUC × dx-AUC LOSO).

GATE 1 (stop/go): seguir só se ≥1 família tiver dx-AUC LOSO ≥ dx-AUC LOSO da FC E site-AUC
sensivelmente menor que o da FC. Caso contrário, parar (negativo honesto).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline

from sigma.eval.loso import loso_splits


def _flatten(X: np.ndarray) -> np.ndarray:
    return X.reshape(X.shape[0], -1) if X.ndim > 2 else np.asarray(X)


class ProfileTools:
    def __init__(self, n_splits: int = 5, seed: int = 0, C: float = 1.0):
        self.n_splits = n_splits
        self.seed = seed
        self.C = C

    def _clf(self):
        return LogisticRegression(max_iter=2000, C=self.C, class_weight="balanced")

    def site_auc(self, X: np.ndarray, sites: np.ndarray) -> float:
        """Quanto a feature VAZA site: OvR macro AUC prevendo o site em CV interno estratificado.

        PCA antes do logreg: em FC de alta dimensão (~76k) o logreg não converge sem redução →
        AUC degenerado. PCA torna a métrica robusta e consistente entre raw/harmonizado.
        """
        X = _flatten(X)
        sites = np.asarray(sites)
        classes, y = np.unique(sites, return_inverse=True)
        if len(classes) < 2:
            return float("nan")
        # n_components <= amostras do MENOR fold de treino (evita erro do PCA no CV)
        n_comp = max(2, min(50, X.shape[1], X.shape[0] // 2))
        clf = make_pipeline(StandardScaler(), PCA(n_components=n_comp, random_state=self.seed),
                            LogisticRegression(max_iter=2000, C=self.C, class_weight="balanced"))
        skf = StratifiedKFold(self.n_splits, shuffle=True, random_state=self.seed)
        proba = cross_val_predict(clf, X, y, cv=skf, method="predict_proba")
        return float(roc_auc_score(y, proba, multi_class="ovr", average="macro"))

    def loso_dx_auc(self, X: np.ndarray, y: np.ndarray, sites: np.ndarray) -> float:
        """Valor invariante: logreg prevendo diagnóstico sob LOSO (pooled, leakage-free)."""
        X = _flatten(X)
        y = np.asarray(y)
        sites = np.asarray(sites)
        probs, labels = np.zeros(len(y)), np.zeros(len(y))
        for test_site, train_sites in loso_splits(sorted(set(sites))):
            tr = np.isin(sites, list(train_sites))
            te = sites == test_site
            sc = StandardScaler().fit(X[tr])                 # ajuste só no treino do fold
            clf = self._clf().fit(sc.transform(X[tr]), y[tr])
            probs[te] = clf.predict_proba(sc.transform(X[te]))[:, 1]
            labels[te] = y[te]
        return float(roc_auc_score(labels, probs))

    def profile(self, families: Dict[str, np.ndarray], y: np.ndarray,
                sites: np.ndarray) -> pd.DataFrame:
        rows = [{"family": name,
                 "site_auc": self.site_auc(X, sites),
                 "loso_dx_auc": self.loso_dx_auc(X, y, sites)}
                for name, X in families.items()]
        return pd.DataFrame(rows).set_index("family")


@dataclass
class GateDecision:
    go: bool
    winners: list
    reason: str


def gate1_decision(profile: pd.DataFrame, fc_name: str = "FC",
                   site_margin: float = 0.03) -> GateDecision:
    """GATE 1: ≥1 família com dx-AUC LOSO ≥ FC E site-AUC < FC - margem."""
    if fc_name not in profile.index:
        raise KeyError(f"perfil precisa conter a família de referência {fc_name!r}")
    fc_dx = profile.loc[fc_name, "loso_dx_auc"]
    fc_site = profile.loc[fc_name, "site_auc"]
    winners = [
        fam for fam in profile.index if fam != fc_name
        and profile.loc[fam, "loso_dx_auc"] >= fc_dx
        and profile.loc[fam, "site_auc"] < fc_site - site_margin
    ]
    go = len(winners) > 0
    reason = (f"GO: {winners} batem dx-AUC da FC ({fc_dx:.3f}) com menos viés de site"
              if go else
              f"STOP: nenhuma família invariante+diagnóstica (FC dx={fc_dx:.3f}, site={fc_site:.3f})")
    return GateDecision(go=go, winners=winners, reason=reason)
