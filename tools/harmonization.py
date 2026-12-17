"""
Leakage-free site harmonization (PR-04) — parametric empirical-Bayes ComBat (Johnson et al. 2007).

Removes additive + multiplicative site (batch) effects from features. The LOSO subtlety: the test
site is unseen, so ComBat is FIT on the training sites only; the held-out site is harmonized from
its OWN features at test time (uses test X, NEVER test labels) — leakage-free. Optionally preserves
covariates of interest (e.g. the diagnosis design) so harmonization does not wash out signal when
sites have imbalanced class ratios.

Three conditions for the paper (PR-04):
  - none      : raw features.
  - leaky     : fit ComBat on ALL sites incl. test (shown only to quantify the inflated gap).
  - leakfree  : fit on train sites; transform test site from its own features (the honest setting).

`site_effect_score` (a site classifier's accuracy) quantifies residual site effect before/after.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np


def _onehot(sites: np.ndarray):
    levels = np.unique(sites)
    M = np.zeros((len(sites), len(levels)), dtype=float)
    for j, lv in enumerate(levels):
        M[sites == lv, j] = 1.0
    return M, levels


@dataclass
class ComBatParams:
    levels: np.ndarray            # batch labels seen at fit
    stand_mean_base: np.ndarray   # grand mean per feature (p,)
    beta_cov: Optional[np.ndarray]  # covariate coefficients (n_cov, p) or None
    var_pooled: np.ndarray        # (p,)
    gamma_star: Dict              # level -> (p,) additive
    delta_star: Dict              # level -> (p,) multiplicative
    gamma_bar: float
    tau2: float
    a_prior: float
    b_prior: float


def _aprior(delta_hat):
    m = delta_hat.mean(); s2 = delta_hat.var()
    return (2 * s2 + m * m) / s2


def _bprior(delta_hat):
    m = delta_hat.mean(); s2 = delta_hat.var()
    return (m * s2 + m ** 3) / s2


def _it_eb(z, gamma_hat, delta_hat, gamma_bar, tau2, a, b, tol=1e-4, maxit=100):
    """Iterative empirical-Bayes posterior for one batch. z: (p, n_batch).

    Note: the posterior mean uses the FIXED original gamma_hat each iteration (standard ComBat);
    only delta is updated. Using the running g_old here would cause a runaway collapse.
    """
    n = z.shape[1]
    g_old, d_old = gamma_hat.copy(), delta_hat.copy()
    for _ in range(maxit):
        g_new = (n * tau2 * gamma_hat + d_old * gamma_bar) / (n * tau2 + d_old)
        resid = z - g_new[:, None]
        sum2 = (resid ** 2).sum(axis=1)
        d_new = (0.5 * sum2 + b) / (n / 2.0 + a - 1.0)
        change = max(np.max(np.abs(g_new - g_old) / (np.abs(g_old) + 1e-8)),
                     np.max(np.abs(d_new - d_old) / (np.abs(d_old) + 1e-8)))
        g_old, d_old = g_new, d_new
        if change < tol:
            break
    return g_old, np.clip(d_old, 1e-6, None)


def combat_fit(X: np.ndarray, sites: np.ndarray, covars: Optional[np.ndarray] = None) -> ComBatParams:
    """Fit parametric ComBat. X: (n_samples, p_features); sites: (n,); covars: (n, n_cov) or None."""
    Y = X.T.astype(float)                       # (p, n)
    p, n = Y.shape
    batch_oh, levels = _onehot(sites)
    design = batch_oh if covars is None else np.hstack([batch_oh, covars])
    B = np.linalg.lstsq(design, Y.T, rcond=None)[0]   # (n_design, p)
    nb = batch_oh.shape[1]
    sizes = batch_oh.sum(axis=0)
    grand = (sizes / n) @ B[:nb]                 # (p,) batch-size-weighted grand mean
    beta_cov = B[nb:] if covars is not None else None
    # pooled variance from residuals
    resid = Y - (design @ B).T
    var_pooled = (resid ** 2).mean(axis=1)
    var_pooled = np.clip(var_pooled, 1e-8, None)

    stand = grand[:, None].copy()
    if covars is not None:
        stand = stand + (covars @ beta_cov).T
    Z = (Y - stand) / np.sqrt(var_pooled)[:, None]

    # per-batch raw estimates
    gamma_hat, delta_hat = {}, {}
    for j, lv in enumerate(levels):
        zb = Z[:, sites == lv]
        gamma_hat[lv] = zb.mean(axis=1)
        delta_hat[lv] = np.clip(zb.var(axis=1), 1e-6, None)
    all_g = np.vstack(list(gamma_hat.values()))
    gamma_bar = float(all_g.mean()); tau2 = float(all_g.var())
    all_d = np.concatenate(list(delta_hat.values()))
    a_prior, b_prior = float(_aprior(all_d)), float(_bprior(all_d))

    gamma_star, delta_star = {}, {}
    for lv in levels:
        zb = Z[:, sites == lv]
        gamma_star[lv], delta_star[lv] = _it_eb(zb, gamma_hat[lv], delta_hat[lv],
                                                gamma_bar, tau2, a_prior, b_prior)
    return ComBatParams(levels, grand, beta_cov, var_pooled, gamma_star, delta_star,
                        gamma_bar, tau2, a_prior, b_prior)


def combat_transform(X: np.ndarray, sites: np.ndarray, params: ComBatParams,
                     covars: Optional[np.ndarray] = None) -> np.ndarray:
    """Harmonize X. Unseen sites are estimated from their OWN features (leakage-free)."""
    Y = X.T.astype(float)
    stand = params.stand_mean_base[:, None].copy()
    if params.beta_cov is not None and covars is not None:
        stand = stand + (covars @ params.beta_cov).T
    Z = (Y - stand) / np.sqrt(params.var_pooled)[:, None]
    out = Z.copy()
    for lv in np.unique(sites):
        cols = sites == lv
        if lv in params.gamma_star:
            g, d = params.gamma_star[lv], params.delta_star[lv]
        else:  # unseen site -> EB-shrink its own stats toward the trained priors
            zb = Z[:, cols]
            g_hat, d_hat = zb.mean(axis=1), np.clip(zb.var(axis=1), 1e-6, None)
            g, d = _it_eb(zb, g_hat, d_hat, params.gamma_bar, params.tau2,
                          params.a_prior, params.b_prior)
        out[:, cols] = (Z[:, cols] - g[:, None]) / np.sqrt(d)[:, None]
    Yc = out * np.sqrt(params.var_pooled)[:, None] + stand
    return Yc.T


def harmonize_loso(X_train, sites_train, X_test, sites_test, mode="leakfree",
                   covars_train=None, covars_test=None):
    """Apply one of {none, leaky, leakfree} within a LOSO fold. Returns (Xtr_h, Xte_h)."""
    if mode == "none":
        return X_train, X_test
    if mode == "leaky":  # demo only: fit on train+test together (inflates performance)
        X = np.vstack([X_train, X_test])
        s = np.concatenate([sites_train, sites_test])
        cov = None if covars_train is None else np.vstack([covars_train, covars_test])
        params = combat_fit(X, s, cov)
        Xh = combat_transform(X, s, params, cov)
        return Xh[: len(X_train)], Xh[len(X_train):]
    if mode == "leakfree":  # honest: fit on train; test harmonized from its own features
        params = combat_fit(X_train, sites_train, covars_train)
        return (combat_transform(X_train, sites_train, params, covars_train),
                combat_transform(X_test, sites_test, params, covars_test))
    raise ValueError(f"unknown mode: {mode}")


def site_effect_score(X: np.ndarray, sites: np.ndarray, seed: int = 0) -> float:
    """Cross-validated accuracy of a site classifier — a proxy for residual site effect.

    ~1/n_sites means site is not recoverable from features (good harmonization)."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline

    # PCA-reduce first: with thousands of FC features and few subjects, a raw classifier overfits
    # and gives uninterpretable (below-chance) CV scores. PCA makes the metric a clean indicator
    # (~max when site is recoverable, ~1/n_sites = chance when harmonization removed it).
    n_comp = int(min(20, X.shape[1], X.shape[0] - 1))
    clf = make_pipeline(StandardScaler(), PCA(n_components=n_comp),
                        LogisticRegression(max_iter=500, random_state=seed))
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    return float(cross_val_score(clf, X, sites, cv=cv).mean())
