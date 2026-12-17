"""
Statistical comparison table from the prediction store (PR-03 output).

For each model vs a reference model, computes: macro AUC (mean over sites) with bootstrap CI,
the Nadeau-Bengio corrected resampled t-test over per-(site,seed) AUC differences, the pooled
DeLong AUC test, and BH-FDR-corrected q-values over the whole family. This is the defensible
ablation/comparison table the paper needs.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from tools.metrics import binary_metrics
from tools.stats import (
    corrected_resampled_ttest, delong_roc_test, bootstrap_ci, benjamini_hochberg,
)


def _per_site_seed_auc(df):
    """DataFrame[model,site,seed,file_id,prob,label] -> dict[(model,site,seed)] = auc."""
    out = {}
    for (model, site, seed), g in df.groupby(["model", "site", "seed"]):
        if g["label"].nunique() < 2:
            continue
        _, _, _, _, auc = binary_metrics(g["label"].to_numpy(), g["prob"].to_numpy())
        if not np.isnan(auc):
            out[(model, site, seed)] = auc
    return out


def macro_auc(aucs, model):
    """Mean over sites of per-site mean AUC (macro)."""
    by_site = {}
    for (m, s, _seed), a in aucs.items():
        if m == model:
            by_site.setdefault(s, []).append(a)
    site_means = [np.mean(v) for v in by_site.values()]
    return float(np.mean(site_means)) if site_means else float("nan")


def build_table(store, reference: str, n_train: int = 900, n_test: int = 100):
    """Return a DataFrame comparing every model in the store against `reference`."""
    df = store.load()
    if df.empty:
        raise ValueError("store is empty")
    aucs = _per_site_seed_auc(df)
    models = sorted(df["model"].unique())

    rows, pvals = [], []
    for m in models:
        macro = macro_auc(aucs, m)
        site_means = list({s: np.mean([a for (mm, ss, _), a in aucs.items() if mm == m and ss == s])
                           for s in df[df.model == m]["site"].unique()}.values())
        _, lo, hi = bootstrap_ci(site_means) if len(site_means) > 1 else (macro, np.nan, np.nan)
        row = {"model": m, "macro_auc": macro, "ci_lo": lo, "ci_hi": hi}
        if m != reference:
            # paired per-(site,seed) AUC diffs for Nadeau-Bengio
            keys = [(s, sd) for (mm, s, sd) in aucs if mm == m
                    and (reference, s, sd) in aucs]
            diffs = [aucs[(m, s, sd)] - aucs[(reference, s, sd)] for (s, sd) in keys]
            if len(diffs) >= 2:
                mean_d, _, p_nb = corrected_resampled_ttest(diffs, n_train, n_test)
                row.update({"delta_auc": mean_d, "p_nadeau_bengio": p_nb})
                pvals.append(p_nb)
                # pooled DeLong on shared subjects
                pa, pb, y = store.paired(m, reference)
                if len(np.unique(y)) == 2:
                    _, _, _, p_dl = delong_roc_test(y, pa, pb)
                    row["p_delong"] = p_dl
        rows.append(row)

    table = pd.DataFrame(rows)
    if pvals:
        _, q = benjamini_hochberg(pvals)
        qmap = dict(zip([r["model"] for r in rows if "p_nadeau_bengio" in r], q))
        table["q_bh_fdr"] = table["model"].map(qmap)
    return table.sort_values("macro_auc", ascending=False).reset_index(drop=True)
