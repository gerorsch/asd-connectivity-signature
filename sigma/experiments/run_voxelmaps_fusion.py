"""Complementaridade FC ⊕ reho sob LOSO — a IMAGEM (reho voxelwise) soma ao GRAFO (FC-CC200)?

No MESMO conjunto de sujeitos (interseção por FILE_ID) e MESMOS folds LOSO, compara:
  FC-só · reho-só · concat(features) · fusão de scores (média de probas).
Se concat/fusão > FC-só (0.724), a imagem captura sinal que a FC perde → resultado forte.

Reusa a FC-Pearson cacheada de run_tangent_loso e o loader/máscara de voxelmaps. C fixo (0.01)
nos dois blocos p/ comparação controlada (mesma regularização).
"""
from __future__ import annotations

import json
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from sigma import config
from sigma.eval.loso import loso_splits
from sigma.experiments.roiseries import load_roiseries
from sigma.experiments.run_tangent_loso import _features, _ROIS
from sigma.experiments.voxelmaps import build_group_mask, load_voxelmaps

C = 0.01


def _reho_X(strategy="filt_global", derivative="reho"):
    """X_voxel (N, n_vox) + fids alinhados, cacheado (build ~1-2min na 1ª vez)."""
    maps_dir = config.DATA_ROOT / "ABIDE_I" / "cpac" / strategy / derivative
    pheno = config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv"
    d = load_voxelmaps(str(maps_dir), str(pheno), derivative, fd_thresh=config.FD_THRESH)
    cache = config.OUTPUTS / "cache" / f"voxelX_{derivative}_{strategy}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        return z["X"], list(z["fids"])
    from nilearn.maskers import NiftiMasker
    mask_img, _ = build_group_mask(d["paths"])
    X = NiftiMasker(mask_img=mask_img, standardize=False).fit_transform(d["paths"]).astype(np.float32)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, X=X, fids=np.array(d["fids"]))
    return X, d["fids"]


def _fold_probs(Xtr, ytr, Xte):
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(C=C, max_iter=2000, solver="liblinear").fit(sc.transform(Xtr), ytr)
    return clf.predict_proba(sc.transform(Xte))[:, 1]


def main(atlas="cc200", strategy="filt_global", derivative="reho"):
    sub, suffix = _ROIS[atlas]
    fc = load_roiseries(str(config.DATA_ROOT / "ABIDE_I" / "cpac" / strategy / sub),
                        str(config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv"),
                        suffix, fd_thresh=config.FD_THRESH)
    Xfc_all = _features(fc["ts"], "correlation", f"{atlas}_{strategy}")   # FC cacheada (→ 0.724)
    fc_idx = {f: i for i, f in enumerate(fc["fids"])}

    t0 = time.time()
    Xre_all, re_fids = _reho_X(strategy, derivative)
    re_idx = {f: i for i, f in enumerate(re_fids)}
    print(f"[load] FC={Xfc_all.shape} reho={Xre_all.shape}  ({time.time()-t0:.0f}s)")

    # interseção alinhada por FILE_ID
    common = sorted(set(fc_idx) & set(re_idx))
    fi = np.array([fc_idx[f] for f in common]); ri = np.array([re_idx[f] for f in common])
    Xfc, Xre = Xfc_all[fi], Xre_all[ri]
    y = fc["y"][fi]; sites = fc["sites"][fi]
    print(f"[align] N_comum={len(common)}  ASD={int(y.sum())}  sites={len(set(sites))}")

    rows = {k: [] for k in ("fc", "reho", "concat", "fusion")}
    for test_site, train_sites in loso_splits(sorted(set(sites))):
        tr = np.where(np.isin(sites, train_sites))[0]; te = np.where(sites == test_site)[0]
        p_fc = _fold_probs(Xfc[tr], y[tr], Xfc[te])
        p_re = _fold_probs(Xre[tr], y[tr], Xre[te])
        # concat: padroniza cada bloco no treino, depois junta
        scf = StandardScaler().fit(Xfc[tr]); scr = StandardScaler().fit(Xre[tr])
        Xc_tr = np.hstack([scf.transform(Xfc[tr]), scr.transform(Xre[tr])])
        Xc_te = np.hstack([scf.transform(Xfc[te]), scr.transform(Xre[te])])
        clf = LogisticRegression(C=C, max_iter=2000, solver="liblinear").fit(Xc_tr, y[tr])
        p_cat = clf.predict_proba(Xc_te)[:, 1]
        p_fus = (p_fc + p_re) / 2
        for k, p in (("fc", p_fc), ("reho", p_re), ("concat", p_cat), ("fusion", p_fus)):
            rows[k].append(roc_auc_score(y[te], p) if len(set(y[te])) > 1 else np.nan)
        print(f"  {test_site:12s} fc={rows['fc'][-1]:.3f} reho={rows['reho'][-1]:.3f} "
              f"concat={rows['concat'][-1]:.3f} fusion={rows['fusion'][-1]:.3f}")

    out = {"atlas": atlas, "derivative": derivative, "N": len(common), "C": C}
    print("\n=== complementaridade FC ⊕ reho (LOSO mean-fold) ===")
    for k in ("fc", "reho", "concat", "fusion"):
        a = np.array(rows[k], float)
        out[k] = {"auc_mean": float(np.nanmean(a)), "auc_std": float(np.nanstd(a))}
        print(f"  {k:8s} {out[k]['auc_mean']:.3f} ± {out[k]['auc_std']:.3f}")
    d_cat = out["concat"]["auc_mean"] - out["fc"]["auc_mean"]
    d_fus = out["fusion"]["auc_mean"] - out["fc"]["auc_mean"]
    out["delta_concat_vs_fc"] = d_cat; out["delta_fusion_vs_fc"] = d_fus
    print(f"  Δ(concat−fc)={d_cat:+.3f}   Δ(fusion−fc)={d_fus:+.3f}   "
          f"(>0 → imagem SOMA à FC)")
    config.OUTPUTS.mkdir(parents=True, exist_ok=True)
    (config.OUTPUTS / f"voxelmaps_fusion_{derivative}_{atlas}_{strategy}.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", choices=list(_ROIS), default="cc200")
    ap.add_argument("--strategy", default="filt_global")
    ap.add_argument("--derivative", default="reho")
    main(**vars(ap.parse_args()))
