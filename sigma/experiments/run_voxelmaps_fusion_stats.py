"""Significância da complementaridade FC ⊕ reho — o Δ da fusão (+0.015) é real ou ruído?

DUAS lentes pareadas (reusa tools/stats.py):
  • DeLong (Sun&Xu 2014): AUCs correlacionados nas predições POOLED por-sujeito (fc vs fusion/concat).
  • Nadeau–Bengio (2003): t-test corrigido nos ΔAUC POR-FOLD (variância inflada por 1/J + n_te/n_tr).
BH-FDR sobre a família de comparações. Reusa o loading/caches de run_voxelmaps_fusion (rápido).
"""
from __future__ import annotations

import json

import numpy as np
from sklearn.metrics import roc_auc_score

from sigma import config
from sigma._reuse import ensure_reuse_on_path
from sigma.eval.loso import loso_splits
from sigma.experiments.roiseries import load_roiseries
from sigma.experiments.run_tangent_loso import _ROIS, _features
from sigma.experiments.run_voxelmaps_fusion import _fold_probs, _reho_X

ensure_reuse_on_path()
from tools.stats import benjamini_hochberg, corrected_resampled_ttest, delong_roc_test  # noqa: E402


def main(atlas="cc200", strategy="filt_global", derivative="reho"):
    sub, suffix = _ROIS[atlas]
    fc = load_roiseries(str(config.DATA_ROOT / "ABIDE_I" / "cpac" / strategy / sub),
                        str(config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv"),
                        suffix, fd_thresh=config.FD_THRESH)
    Xfc_all = _features(fc["ts"], "correlation", f"{atlas}_{strategy}")
    fc_idx = {f: i for i, f in enumerate(fc["fids"])}
    Xre_all, re_fids = _reho_X(strategy, derivative)
    re_idx = {f: i for i, f in enumerate(re_fids)}
    common = sorted(set(fc_idx) & set(re_idx))
    fi = np.array([fc_idx[f] for f in common]); ri = np.array([re_idx[f] for f in common])
    Xfc, Xre = Xfc_all[fi], Xre_all[ri]
    y = fc["y"][fi]; sites = fc["sites"][fi]
    print(f"[align] N={len(common)}  ASD={int(y.sum())}  sites={len(set(sites))}")

    # pooled per-subject preds + per-fold AUCs
    P = {k: [] for k in ("fc", "reho", "concat", "fusion")}; Y = []
    perfold = {k: [] for k in P}
    n_tests = []
    for test_site, train_sites in loso_splits(sorted(set(sites))):
        tr = np.where(np.isin(sites, train_sites))[0]; te = np.where(sites == test_site)[0]
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        p_fc = _fold_probs(Xfc[tr], y[tr], Xfc[te])
        p_re = _fold_probs(Xre[tr], y[tr], Xre[te])
        scf = StandardScaler().fit(Xfc[tr]); scr = StandardScaler().fit(Xre[tr])
        Xc_tr = np.hstack([scf.transform(Xfc[tr]), scr.transform(Xre[tr])])
        Xc_te = np.hstack([scf.transform(Xfc[te]), scr.transform(Xre[te])])
        p_cat = LogisticRegression(C=0.01, max_iter=2000, solver="liblinear").fit(Xc_tr, y[tr]).predict_proba(Xc_te)[:, 1]
        p_fus = (p_fc + p_re) / 2
        for k, p in (("fc", p_fc), ("reho", p_re), ("concat", p_cat), ("fusion", p_fus)):
            P[k].extend(p.tolist())
            perfold[k].append(roc_auc_score(y[te], p) if len(set(y[te])) > 1 else np.nan)
        Y.extend(y[te].tolist()); n_tests.append(len(te))
    Y = np.array(Y); P = {k: np.array(v) for k, v in P.items()}

    N = len(common); n_te = float(np.mean(n_tests)); n_tr = N - n_te
    out = {"atlas": atlas, "derivative": derivative, "N": N,
           "auc_pooled": {k: float(roc_auc_score(Y, P[k])) for k in P},
           "auc_meanfold": {k: float(np.nanmean(perfold[k])) for k in P}}
    print("\nAUC pooled :", {k: round(v, 3) for k, v in out["auc_pooled"].items()})
    print("AUC meanfold:", {k: round(v, 3) for k, v in out["auc_meanfold"].items()})

    # ── DeLong (pooled, pareado) vs fc ───────────────────────────────────────
    print("\n=== DeLong (pooled, vs FC) ===")
    delong = {}
    for k in ("reho", "concat", "fusion"):
        a_fc, a_k, z, p = delong_roc_test(Y, P["fc"], P[k])
        delong[k] = {"auc_fc": a_fc, "auc_other": a_k, "z": z, "p": p}
        print(f"  fc vs {k:7s}: AUC {a_fc:.3f} vs {a_k:.3f}  z={z:+.2f}  p={p:.3f}")

    # ── Nadeau–Bengio (por-fold ΔAUC, vs fc) ─────────────────────────────────
    print("\n=== Nadeau–Bengio (ΔAUC por-fold, vs FC) ===")
    nb = {}
    for k in ("concat", "fusion"):
        diffs = np.array(perfold[k]) - np.array(perfold["fc"])
        mask = ~np.isnan(diffs)
        md, t, p = corrected_resampled_ttest(diffs[mask], n_train=n_tr, n_test=n_te)
        nb[k] = {"mean_diff": md, "t": t, "p": p}
        print(f"  {k:7s} − fc: Δ={md:+.3f}  t={t:+.2f}  p={p:.3f}  (corrigido)")

    # ── BH-FDR sobre a família (DeLong+NB dos testes de complementaridade) ────
    fam = [("delong_concat", delong["concat"]["p"]), ("delong_fusion", delong["fusion"]["p"]),
           ("nb_concat", nb["concat"]["p"]), ("nb_fusion", nb["fusion"]["p"])]
    rej, q = benjamini_hochberg([p for _, p in fam])
    print("\n=== BH-FDR (família de 4 testes de complementaridade) ===")
    for (name, p), r, qq in zip(fam, rej, q):
        print(f"  {name:16s} p={p:.3f}  q={qq:.3f}  {'SIGNIF' if r else 'n.s.'}")
    out["delong"] = delong; out["nadeau_bengio"] = nb
    out["bh"] = {name: {"p": p, "q": float(qq), "reject": bool(r)}
                 for (name, p), r, qq in zip(fam, rej, q)}
    config.OUTPUTS.mkdir(parents=True, exist_ok=True)
    (config.OUTPUTS / f"voxelmaps_fusion_stats_{derivative}_{atlas}.json").write_text(json.dumps(out, indent=2))
    print(f"\n[json] voxelmaps_fusion_stats_{derivative}_{atlas}.json")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", choices=list(_ROIS), default="cc200")
    ap.add_argument("--strategy", default="filt_global")
    ap.add_argument("--derivative", default="reho")
    main(**vars(ap.parse_args()))
