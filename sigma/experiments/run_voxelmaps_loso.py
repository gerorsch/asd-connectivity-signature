"""Decoding LINEAR de mapas voxelwise (reho/alff/...) sob LOSO — dois desfechos, nenhum pré-julgado:

  (1) AUC  : mapas voxelwise batem/empatam/ficam abaixo da FC-CC200 linear (âncora 0.724)?
  (2) MAPA : o coeficiente linear É a função de decisão (fiel por construção). Agregamos entre
             os 20 folds → mapa médio + mapa de ESTABILIDADE (consistência de sinal), e um
             CONTROLE DE SITE (o mapa-ASD coincide espacialmente com o que separa scanners?).

Modelo linear cujos pesos vivem no espaço do cérebro: LogisticRegression L2 sobre voxels
mascarados; `masker.inverse_transform(coef)` → mapa .nii.gz. Reusa o LOSO canônico do MOSAIC.

Rodar (protótipo 1 fold):   python -m sigma.experiments.run_voxelmaps_loso --derivative reho --fold-only
Rodar (completo):           python -m sigma.experiments.run_voxelmaps_loso --derivative reho
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from sigma import config
from sigma.eval.loso import loso_splits, stratified_val_indices
from sigma.experiments.voxelmaps import build_group_mask, load_voxelmaps

C_GRID = [0.001, 0.01, 0.1, 1.0]


def _fit_pick_C(Xtr, ytr, C_grid, seed):
    """Escolhe C por AUC de validação (split estratificado dos TREINOS; sem tocar no site de teste)."""
    tr_idx, va_idx = stratified_val_indices(ytr, val_frac=0.2, seed=seed)
    best_C, best_auc = C_grid[0], -1.0
    for C in C_grid:
        # liblinear (coordinate descent): rápido e convergente em dados largos n<<p
        clf = LogisticRegression(max_iter=2000, C=C, class_weight="balanced", solver="liblinear")
        clf.fit(Xtr[tr_idx], ytr[tr_idx])
        p = clf.predict_proba(Xtr[va_idx])[:, 1]
        auc = roc_auc_score(ytr[va_idx], p) if len(set(ytr[va_idx])) > 1 else 0.5
        if auc > best_auc:
            best_auc, best_C = auc, C
    clf = LogisticRegression(max_iter=2000, C=best_C, class_weight="balanced", solver="liblinear")
    clf.fit(Xtr, ytr)
    return clf, best_C


def _site_control_map(X, sites, seed):
    """Mapa de saliência de SITE: |coef| de um logreg multinomial que prevê o scanner.
    Diagnóstico do espaço de features (não é o classificador) → serve de controle negativo."""
    from sklearn.multiclass import OneVsRestClassifier

    sc = StandardScaler().fit(X)
    # liblinear não faz multiclasse sozinho no sklearn>=1.9 → OvR explícito (20 fits binários rápidos)
    base = LogisticRegression(max_iter=1000, C=0.1, class_weight="balanced", solver="liblinear")
    clf = OneVsRestClassifier(base).fit(sc.transform(X), sites)
    # OvR não expõe .coef_ no sklearn>=1.9 → montar (n_sites, n_vox) dos estimadores binários
    coef = np.vstack([est.coef_.ravel() for est in clf.estimators_])
    return np.linalg.norm(coef, axis=0)   # saliência por voxel = norma L2 entre classes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--derivative", required=True,
                    help="reho | alff | falff | vmhc | degree_binarize | degree_weighted")
    ap.add_argument("--pipeline", default="cpac")
    ap.add_argument("--strategy", default="filt_global")   # casar com a FC-CC200 baseline
    ap.add_argument("--within-z", action="store_true",
                    help="z-score intra-sujeito (média/desvio na máscara) antes do StandardScaler")
    ap.add_argument("--coverage", type=float, default=0.9)
    ap.add_argument("--fold-only", action="store_true", help="protótipo: roda só o 1º fold")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=config.SEED)
    args = ap.parse_args()

    from nilearn.maskers import NiftiMasker  # import tardio (pesado)

    maps_dir = config.DATA_ROOT / "ABIDE_I" / args.pipeline / args.strategy / args.derivative
    pheno = config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv"
    tag = f"voxelmaps_{args.derivative}_{args.strategy}"
    print(f"[load] {maps_dir}")
    d = load_voxelmaps(str(maps_dir), str(pheno), args.derivative,
                       fd_thresh=config.FD_THRESH, limit=args.limit)
    paths, y, sites = d["paths"], d["y"], d["sites"]
    print(f"[load] N={len(paths)}  ASD={int(y.sum())}  TDC={int((1 - y).sum())}  "
          f"sites={len(set(sites))}")

    # máscara fixa (GM ∩ cobertura) e vetorização
    t0 = time.time()
    mask_img, ref = build_group_mask(paths, coverage=args.coverage)
    masker = NiftiMasker(mask_img=mask_img, standardize=False)
    X = masker.fit_transform(paths).astype(np.float32)      # (N, n_vox)
    if args.within_z:
        X = (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-8)
    n_vox = X.shape[1]
    print(f"[mask] n_vox={n_vox}  X={X.shape}  ({time.time() - t0:.0f}s)")

    # ── laço LOSO ────────────────────────────────────────────────────────────
    folds = loso_splits(sorted(set(sites)))
    if args.fold_only:
        folds = folds[:1]
    aucs, per_fold, coefs = [], [], []
    for test_site, train_sites in folds:
        tr = np.isin(sites, list(train_sites)); te = sites == test_site
        sc = StandardScaler().fit(X[tr])
        clf, C = _fit_pick_C(sc.transform(X[tr]), y[tr], C_GRID, args.seed)
        p = clf.predict_proba(sc.transform(X[te]))[:, 1]
        auc = roc_auc_score(y[te], p) if len(set(y[te])) > 1 else float("nan")
        aucs.append(auc); per_fold.append({"site": test_site, "auc": auc, "C": C, "n_te": int(te.sum())})
        coefs.append(clf.coef_.ravel() / (np.linalg.norm(clf.coef_) + 1e-12))  # direção unitária p/ comparar folds
        print(f"  {test_site:12s}  AUC={auc:.3f}  C={C}  n_te={int(te.sum())}")

    aucs = np.array(aucs, dtype=float)
    coefs = np.vstack(coefs)                          # (n_folds, n_vox)
    mean_map = coefs.mean(0)
    sign_consistency = np.abs(np.sign(coefs).mean(0))  # 1=sinal idêntico em todos os folds

    out = {
        "tag": tag, "derivative": args.derivative, "strategy": args.strategy,
        "within_z": args.within_z, "n_subjects": len(paths), "n_vox": int(n_vox),
        "n_folds": len(folds),
        "auc_mean": float(np.nanmean(aucs)), "auc_std": float(np.nanstd(aucs)),
        "auc_baseline_fc_cc200_linear": 0.724,
        "per_fold": per_fold,
    }

    # ── mapas + controle de site (só no run completo) ────────────────────────
    if not args.fold_only:
        site_sal = _site_control_map(X, sites, args.seed)
        r = float(np.corrcoef(np.abs(mean_map), site_sal)[0, 1])
        out["site_contamination_r"] = r      # corr(|mapa-ASD|, saliência-de-site) sobre voxels
        print(f"[site-control] corr(|ASD map|, site salience) = {r:.3f}  "
              f"(alto → mapa contaminado por scanner)")
        config.OUTPUTS.mkdir(parents=True, exist_ok=True)
        masker.inverse_transform(mean_map).to_filename(str(config.OUTPUTS / f"{tag}_meanmap.nii.gz"))
        masker.inverse_transform(sign_consistency).to_filename(str(config.OUTPUTS / f"{tag}_stability.nii.gz"))
        masker.inverse_transform(site_sal).to_filename(str(config.OUTPUTS / f"{tag}_sitemap.nii.gz"))
        print(f"[maps] escritos em {config.OUTPUTS}/{tag}_{{meanmap,stability,sitemap}}.nii.gz")

    config.OUTPUTS.mkdir(parents=True, exist_ok=True)
    json_path = config.OUTPUTS / f"{tag}{'_fold0' if args.fold_only else '_loso'}.json"
    json_path.write_text(json.dumps(out, indent=2))
    print(f"\n=== {args.derivative} ===  AUC_LOSO = {out['auc_mean']:.3f} ± {out['auc_std']:.3f} "
          f"(baseline FC-CC200 linear = 0.724)")
    print(f"[json] {json_path}")


if __name__ == "__main__":
    main()
