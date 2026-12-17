"""Direção B — Harmonização ativa medida sob LOSO no plano site-AUC × dx-AUC.

Reusa o ComBat leakage-free do MOSAIC (tools/harmonization.py): ajusta no TREINO do fold e
harmoniza o site de teste a partir das PRÓPRIAS features (sem rótulo) — honesto sob LOSO.

Para cada modo {none, leakfree, leaky}:
  - dx-AUC LOSO  : logreg sobre FC harmonizada (preserva/recupera diagnóstico?).
  - site-AUC     : decodabilidade do site na FC harmonizada (viés residual — deve CAIR).
'leaky' (ajuste com o teste junto) é controle NEGATIVO: infla, mostra por que LOSO leakage-free importa.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

from sigma.eval.loso import loso_splits
from sigma.eval.profiling import ProfileTools
from sigma._reuse import ensure_reuse_on_path

ensure_reuse_on_path()
from tools.harmonization import harmonize_loso  # noqa: E402

MODES = ("none", "leakfree", "leaky")


class HarmonizationTools:
    def __init__(self, C: float = 1.0, seed: int = 0):
        self.C = C
        self.seed = seed

    def _clf(self):
        return LogisticRegression(max_iter=2000, C=self.C, class_weight="balanced")

    def run_mode(self, X: np.ndarray, y: np.ndarray, sites: np.ndarray, mode: str) -> dict:
        """LOSO: dx leakage-free + coleta FC harmonizada do site de teste (papel held-out)."""
        X = np.asarray(X, float); y = np.asarray(y); sites = np.asarray(sites)
        probs = np.zeros(len(y)); harm = np.zeros_like(X)
        for test_site, train_sites in loso_splits(sorted(set(sites))):
            tr = np.isin(sites, list(train_sites)); te = sites == test_site
            Xtr_h, Xte_h = harmonize_loso(X[tr], sites[tr], X[te], sites[te], mode=mode)
            sc = StandardScaler().fit(Xtr_h)
            clf = self._clf().fit(sc.transform(Xtr_h), y[tr])
            probs[te] = clf.predict_proba(sc.transform(Xte_h))[:, 1]
            harm[te] = Xte_h
        return dict(probs=probs, labels=y, harmonized=harm, sites=sites)

    def evaluate(self, X, y, sites, modes=MODES) -> dict:
        """Para cada modo: dx-AUC LOSO + site-AUC residual + predições (p/ DeLong pareado)."""
        pt = ProfileTools(seed=self.seed)
        out = {}
        for mode in modes:
            r = self.run_mode(X, y, sites, mode)
            out[mode] = dict(
                dx_auc=float(roc_auc_score(r["labels"], r["probs"])),
                site_auc=pt.site_auc(r["harmonized"], sites),
                probs=r["probs"], labels=r["labels"])
        return out
