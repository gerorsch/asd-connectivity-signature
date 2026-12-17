"""
Statistical testing for model comparison under CV/LOSO (PR-03) — the core of defensibility.

- corrected_resampled_ttest (Nadeau & Bengio 2003): the naive paired t-test over CV resamples
  underestimates variance (folds share training data) and inflates Type-I error. The correction
  inflates the variance by (1/J + n_test/n_train). This is the primary model-comparison test.
- delong_roc_test (fast DeLong, Sun & Xu 2014): p-value for the difference of two correlated AUCs
  on the same subjects (uses the per-subject logits from the prediction store).
- bootstrap_ci: CIs for any statistic (report CI95% alongside p, never p alone).
- benjamini_hochberg: FDR control over the frozen family of ablation tests.
- cohens_d: effect size.
"""
from __future__ import annotations

from typing import Callable, Sequence, Tuple

import numpy as np
from scipy import stats


# ----------------------------- Nadeau-Bengio --------------------------------
def corrected_resampled_ttest(
    diffs: Sequence[float], n_train: int, n_test: int
) -> Tuple[float, float, float]:
    """Corrected resampled t-test over per-resample score differences (a - b).

    Returns (mean_diff, t_stat, p_value). Variance corrected by (1/J + n_test/n_train).
    """
    d = np.asarray(diffs, dtype=float)
    J = len(d)
    if J < 2:
        raise ValueError("need >=2 resamples")
    mean = float(d.mean())
    var = float(d.var(ddof=1))
    if var == 0.0:
        return mean, float("nan"), 1.0
    corrected_var = var * (1.0 / J + n_test / n_train)
    t = mean / np.sqrt(corrected_var)
    p = float(2 * stats.t.sf(abs(t), df=J - 1))
    return mean, float(t), p


# ------------------------------- DeLong -------------------------------------
def _midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    z = x[order]
    n = len(x)
    t = np.zeros(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n, dtype=float)
    out[order] = t
    return out


def _fast_delong(preds_sorted: np.ndarray, m: int):
    """preds_sorted: (k, N) with the m positive-label columns first. Returns (aucs, cov)."""
    n = preds_sorted.shape[1] - m
    k = preds_sorted.shape[0]
    pos, neg = preds_sorted[:, :m], preds_sorted[:, m:]
    tx = np.vstack([_midrank(pos[r]) for r in range(k)])
    ty = np.vstack([_midrank(neg[r]) for r in range(k)])
    tz = np.vstack([_midrank(preds_sorted[r]) for r in range(k)])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.atleast_2d(np.cov(v01))
    sy = np.atleast_2d(np.cov(v10))
    cov = sx / m + sy / n
    return aucs, cov


def delong_roc_test(y_true: Sequence[int], prob_a: Sequence[float], prob_b: Sequence[float]):
    """Return (auc_a, auc_b, z, p) for H0: AUC_a == AUC_b (paired, same subjects)."""
    y = np.asarray(y_true)
    if len(np.unique(y)) < 2:
        raise ValueError("need both classes present")
    order = np.argsort(-y, kind="mergesort")  # positives (label 1) first
    m = int((y == 1).sum())
    preds = np.vstack((np.asarray(prob_a, float), np.asarray(prob_b, float)))[:, order]
    aucs, cov = _fast_delong(preds, m)
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if var <= 0:
        z = 0.0 if aucs[0] == aucs[1] else np.inf * np.sign(aucs[0] - aucs[1])
    else:
        z = (aucs[0] - aucs[1]) / np.sqrt(var)
    p = float(2 * stats.norm.sf(abs(z))) if np.isfinite(z) else 0.0
    return float(aucs[0]), float(aucs[1]), float(z), p


# ----------------------------- bootstrap / FDR / effect size ----------------
def bootstrap_ci(values: Sequence[float], stat: Callable = np.mean,
                 n_boot: int = 1000, alpha: float = 0.05, seed: int = 0):
    """Percentile bootstrap CI. Returns (point, lo, hi)."""
    rng = np.random.default_rng(seed)
    v = np.asarray(values, dtype=float)
    boots = np.array([stat(rng.choice(v, size=len(v), replace=True)) for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(stat(v)), float(lo), float(hi)


def benjamini_hochberg(pvals: Sequence[float], alpha: float = 0.05):
    """BH-FDR. Returns (reject: bool array, qvalues: array)."""
    from statsmodels.stats.multitest import multipletests

    reject, q, _, _ = multipletests(np.asarray(pvals, float), alpha=alpha, method="fdr_bh")
    return reject, q


def cohens_d(a: Sequence[float], b: Sequence[float]) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    na, nb = len(a), len(b)
    pooled = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return float((a.mean() - b.mean()) / pooled) if pooled > 0 else 0.0
