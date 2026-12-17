"""C1.2–C1.4 (+ R1/R2) — Modelos e avaliação LOSO para a classificação por par de redes.

Modelos (logreg L2, StandardScaler ajustado SÓ no treino de cada fold):
  M0-fix  19.900 arestas          C=0.01 fixo (reproduz o baseline do TCC)
  M0-cv   19.900 arestas          C por CV interna (R1)
  M1-fix  7 pares canônicos       C=0.01 fixo (continuidade com o v1)
  M1-cv   7 pares canônicos       C por CV interna
  M2-cv   36 pares                C por CV interna
  M3a-cv  7 re-selec/fold |T_uv|  C por CV interna  (critério v1: |T_uv| puro)
  M3b-cv  7 re-selec/fold |T_uv| com FD-residualização NA SELEÇÃO (R2), features BRUTAS no treino

Seleção de C (R1): por fold LOSO, grade C=logspace(-4,2,13), **GroupKFold(5) agrupado por SITE**
usando só os 19 sites de treino (CV interna que NÃO quebra sites → sem vazamento). Critério: maior
AUC média entre folds internos; empate → menor C.

Reusa: loso_splits, _stouffer_Z, _net_contrast, _motion_residualize, delong_roc_test,
corrected_resampled_ttest.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from sigma._reuse import ensure_reuse_on_path
from sigma.eval.loso import loso_splits
from sigma.experiments.feature_pipeline import _motion_residualize
from sigma.experiments.run_dmn_linear_confirm import _net_contrast, _stouffer_Z
from sigma.experiments.sevenpair_data import PAIR_NAMES, PAIRS

ensure_reuse_on_path()
from tools.stats import corrected_resampled_ttest, delong_roc_test  # noqa: E402

C_FIXED = 0.01
C_GRID = np.logspace(-4, 2, 13)          # 1e-4 … 1e2, 13 pontos
INNER_SPLITS = 5


class SevenPairModelTools:
    def __init__(self, feats, C: float = C_FIXED):
        self.f = feats
        self.C = C
        self.y = feats.y
        self.sites = feats.sites
        self.folds = loso_splits(sorted(set(self.sites)))

    # ---- seleção interna de C (GroupKFold por site) -----------------------
    def _pick_C(self, X, tr, grid=C_GRID):
        """CV interna nos sites de treino: GroupKFold por site, maior AUC média; empate→menor C."""
        y, sites = self.y, self.sites
        groups = sites[tr]
        n_splits = min(INNER_SPLITS, len(set(groups)))
        gkf = GroupKFold(n_splits=n_splits)
        aucs = np.full((len(grid), n_splits), np.nan)
        for j, (itr, iva) in enumerate(gkf.split(X[tr], y[tr], groups)):
            Xtr, Xva = X[tr][itr], X[tr][iva]
            ytr, yva = y[tr][itr], y[tr][iva]
            if len(set(yva)) < 2 or len(set(ytr)) < 2:
                continue
            sc = StandardScaler().fit(Xtr)
            Xtr_s, Xva_s = sc.transform(Xtr), sc.transform(Xva)
            for i, C in enumerate(grid):
                clf = LogisticRegression(C=C, max_iter=2000).fit(Xtr_s, ytr)
                aucs[i, j] = roc_auc_score(yva, clf.predict_proba(Xva_s)[:, 1])
        mean_auc = np.nanmean(aucs, axis=1)
        best = np.nanmax(mean_auc)
        cand = np.where(mean_auc >= best - 1e-9)[0]      # empate → menor C (grade ascendente)
        return float(grid[cand[0]])

    # ---- núcleo LOSO (C fixo OU CV por fold) ------------------------------
    def _loso(self, X, C=None, grid=None):
        y, sites = self.y, self.sites
        probs = np.full(len(y), np.nan)
        fold_auc, per_site, chosen_C, ntr, nte = [], {}, [], [], []
        for test_site, train_sites in self.folds:
            tr = np.where(np.isin(sites, train_sites))[0]
            te = np.where(sites == test_site)[0]
            Cf = self._pick_C(X, tr, grid) if grid is not None else (self.C if C is None else C)
            chosen_C.append(Cf)
            sc = StandardScaler().fit(X[tr])
            clf = LogisticRegression(C=Cf, max_iter=2000).fit(sc.transform(X[tr]), y[tr])
            p = clf.predict_proba(sc.transform(X[te]))[:, 1]
            probs[te] = p
            auc = roc_auc_score(y[te], p) if len(set(y[te])) > 1 else np.nan
            fold_auc.append(auc)
            per_site[test_site] = dict(auc=None if np.isnan(auc) else round(float(auc), 4),
                                       n=int(len(te)), n_asd=int(y[te].sum()), C=round(Cf, 5))
            ntr.append(len(tr)); nte.append(len(te))
        return self._pack(y, probs, fold_auc, per_site, ntr, nte, chosen_C)

    # ---- M3: seleção aninhada (|T_uv|, opcional FD-residualização) --------
    def m3_nested(self, X36, k=7, residualize_fd=False, grid=None):
        y, sites, ia, ib = self.y, self.sites, self.f.ia, self.f.ib
        probs = np.full(len(y), np.nan)
        fold_auc, per_site, selections, chosen_C, ntr, nte = [], {}, [], [], [], []
        for test_site, train_sites in self.folds:
            tr = np.where(np.isin(sites, train_sites))[0]
            te = np.where(sites == test_site)[0]
            # critério de seleção: arestas brutas ou FD-residualizadas (fit só no treino)
            Xsel = _motion_residualize(self.f.X_edges, self.f.fd, tr) if residualize_fd else self.f.X_edges
            Zc = _stouffer_Z(Xsel[tr], y[tr], sites[tr], sorted(set(sites[tr])))
            M = _net_contrast(Zc, ia, ib)
            Tvec = np.array([M[a, b] for a, b in PAIRS])
            top = np.sort(np.argsort(-np.abs(Tvec))[:k])
            Cf = self._pick_C(X36[:, top], tr, grid) if grid is not None else (self.C)
            chosen_C.append(Cf)
            sc = StandardScaler().fit(X36[np.ix_(tr, top)])
            clf = LogisticRegression(C=Cf, max_iter=2000).fit(sc.transform(X36[np.ix_(tr, top)]), y[tr])
            p = clf.predict_proba(sc.transform(X36[np.ix_(te, top)]))[:, 1]
            probs[te] = p
            auc = roc_auc_score(y[te], p) if len(set(y[te])) > 1 else np.nan
            fold_auc.append(auc)
            per_site[test_site] = dict(auc=None if np.isnan(auc) else round(float(auc), 4),
                                       n=int(len(te)), n_asd=int(y[te].sum()), C=round(Cf, 5))
            selections.append(dict(test_site=test_site, selected_idx=[int(i) for i in top],
                                   selected_names=[PAIR_NAMES[i] for i in top]))
            ntr.append(len(tr)); nte.append(len(te))
        canon = set(self.f.canonical7()["indices"])
        saldmn = PAIR_NAMES.index("VentralAttn(Sal)|Default(DMN)")
        for s in selections:
            s["n_overlap_canonical"] = len(canon & set(s["selected_idx"]))
            s["has_salience_dmn"] = bool(saldmn in s["selected_idx"])
        out = self._pack(y, probs, fold_auc, per_site, ntr, nte, chosen_C)
        out["selections"] = selections
        out["n_salience_dmn"] = sum(s["has_salience_dmn"] for s in selections)
        out["mean_overlap"] = round(float(np.mean([s["n_overlap_canonical"] for s in selections])), 2)
        out["full_recovery_folds"] = int(sum(s["n_overlap_canonical"] == len(canon) for s in selections))
        return out

    # ---- nulo de 7 pares aleatórios (C fixo OU CV) ------------------------
    def random_null(self, X36, n_draws=200, k=7, seed_base=0, grid=None):
        aucs, draws = [], []
        for s in range(n_draws):
            rng = np.random.default_rng(seed_base + s)
            sel = np.sort(rng.choice(len(PAIRS), size=k, replace=False))
            aucs.append(self._loso(X36[:, sel], grid=grid)["pooled"])
            draws.append([int(i) for i in sel])
        return np.array(aucs), draws

    # ---- utilidades -------------------------------------------------------
    def _pack(self, y, probs, fold_auc, per_site, ntr, nte, chosen_C):
        return dict(
            pooled=round(float(roc_auc_score(y, probs)), 4),
            mean_fold=round(float(np.nanmean(fold_auc)), 4),
            std_fold=round(float(np.nanstd(fold_auc)), 4),
            bal_acc=round(float(balanced_accuracy_score(y, (probs >= 0.5).astype(int))), 4),
            fold_auc=[None if np.isnan(a) else round(float(a), 4) for a in fold_auc],
            per_site=per_site, probs=probs,
            n_train=float(np.mean(ntr)), n_test=float(np.mean(nte)),
            chosen_C=[round(c, 5) for c in chosen_C],
            C_median=round(float(np.median(chosen_C)), 5),
            C_unique=sorted(set(round(c, 5) for c in chosen_C)),
        )

    @staticmethod
    def delong(y, probs_a, probs_b):
        auc_a, auc_b, z, p = delong_roc_test(y, probs_a, probs_b)
        return dict(auc_a=round(auc_a, 4), auc_b=round(auc_b, 4), z=round(float(z), 4), p=float(p))

    @staticmethod
    def nadeau_bengio(fold_auc_a, fold_auc_b, n_train, n_test):
        a = np.array([np.nan if v is None else v for v in fold_auc_a], float)
        b = np.array([np.nan if v is None else v for v in fold_auc_b], float)
        m = ~(np.isnan(a) | np.isnan(b))
        mean_d, t, p = corrected_resampled_ttest((a - b)[m].tolist(),
                                                 n_train=int(round(n_train)), n_test=int(round(n_test)))
        return dict(mean_diff=round(float(mean_d), 4), t=round(float(t), 4), p=float(p),
                    n_folds=int(m.sum()))
