"""FC tangente vs Pearson sob LOSO — a aposta de maior respaldo na literatura para furar o teto 0.76.

Por fold (leakage-free): tangente ajustado no treino; depois {none, leakfree-ComBat} × {logreg, svm-rbf}.
DeLong de cada condição vs o baseline Pearson+logreg (mesmos sujeitos).

Uso: python -m sigma.experiments.run_tangent --atlas cc400 --strategy nofilt_noglobal
"""
from __future__ import annotations

import argparse

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

from sigma import config
from sigma.experiments.roiseries import load_roiseries
from sigma.experiments.extract import FeatureExtractionTools
from sigma.features.tangent_fc import TangentFcTools
from sigma.eval.loso import loso_splits
from sigma.eval.stats import delong_roc_test
from sigma._reuse import ensure_reuse_on_path

ensure_reuse_on_path()
from tools.harmonization import harmonize_loso  # noqa: E402

_ROIS = {"cc400": ("rois_cc400", "_rois_cc400.1D"), "cc200": ("rois_cc200", "_rois_cc200.1D")}


def _score(clf_name, Xtr, ytr, Xte):
    from sklearn.decomposition import PCA
    sc = StandardScaler().fit(Xtr)
    Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    if clf_name == "logreg":
        clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Xtr, ytr)
        return clf.predict_proba(Xte)[:, 1]
    # SVM-RBF em alta dimensão é impraticável → PCA(200) leakage-free antes do kernel
    d = min(200, Xtr.shape[0] - 1, Xtr.shape[1])
    pca = PCA(n_components=d, random_state=0).fit(Xtr)
    clf = SVC(kernel="rbf", class_weight="balanced", gamma="scale").fit(pca.transform(Xtr), ytr)
    return clf.decision_function(pca.transform(Xte))


def main(atlas="cc400", strategy="nofilt_noglobal", n_jobs=-1):
    config.setup_determinism()
    sub, suffix = _ROIS[atlas]
    tag = f"{atlas}_{strategy}"
    rois_dir = str(config.DATA_ROOT / "ABIDE_I" / "cpac" / strategy / sub)
    pheno = str(config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv")

    print(f"[1/3] {tag}: séries + FC Pearson (baseline cacheada) ...")
    data = load_roiseries(rois_dir, pheno, suffix, fd_thresh=config.FD_THRESH)
    ts, y, sites = data["ts"], np.asarray(data["y"]), np.asarray(data["sites"])
    ext = FeatureExtractionTools(data_dir="-", cache_dir=str(config.OUTPUTS / "cache"), n_jobs=n_jobs)
    FC = ext.extract_families(ts, tag=tag)["FC"]

    conds = [("tangent", "logreg", "none"), ("tangent", "logreg", "leakfree"),
             ("tangent", "svm", "none"), ("tangent", "svm", "leakfree")]
    probs = {c: np.zeros(len(y)) for c in conds}
    base = np.zeros(len(y))                                  # Pearson + logreg (baseline)

    print("[2/3] LOSO: tangente por fold (leakage-free) + Pearson baseline ...")
    for i, (test_site, train_sites) in enumerate(loso_splits(sorted(set(sites))), 1):
        tr = np.where(np.isin(sites, list(train_sites)))[0]
        te = np.where(sites == test_site)[0]
        base[te] = _score("logreg", FC[tr], y[tr], FC[te])  # baseline Pearson
        Xtr_t, Xte_t = TangentFcTools().fit_transform_loso([ts[j] for j in tr], [ts[j] for j in te])
        for mode in ("none", "leakfree"):
            Xtr_h, Xte_h = harmonize_loso(Xtr_t, sites[tr], Xte_t, sites[te], mode=mode)
            for clf in ("logreg", "svm"):
                probs[("tangent", clf, mode)][te] = _score(clf, Xtr_h, y[tr], Xte_h)
        print(f"  fold {i}/{len(set(sites))} {test_site} ok", flush=True)

    print("\n[3/3] resultados (dx-AUC LOSO; DeLong vs Pearson+logreg):\n")
    base_auc = roc_auc_score(y, base)
    print(f"  {'Pearson+logreg (base)':28s} {base_auc:.3f}")
    rows = [("pearson_logreg", base_auc, np.nan, np.nan)]
    for c in conds:
        auc = roc_auc_score(y, probs[c])
        _, _, _, p = delong_roc_test(y, base, probs[c])
        name = f"tangent+{c[1]}+{c[2]}"
        print(f"  {name:28s} {auc:.3f}   Δ={auc-base_auc:+.3f}  DeLong p={p:.4f}")
        rows.append((name, auc, auc - base_auc, p))

    best = max(rows[1:], key=lambda r: r[1])
    verdict = (f"GANHO: {best[0]} = {best[1]:.3f} (Δ{best[2]:+.3f}, p={best[3]:.4f}) supera o teto"
               if best[1] > base_auc + 0.005 else
               f"SEM GANHO: melhor tangente {best[1]:.3f} não supera Pearson {base_auc:.3f}")
    print("\n" + "=" * 78 + f"\n{verdict}\n" + "=" * 78)

    out = config.OUTPUTS / "tangent"; out.mkdir(parents=True, exist_ok=True)
    import pandas as pd
    pd.DataFrame(rows, columns=["model", "dx_auc", "delta", "delong_p"]).to_csv(
        out / f"tangent_{tag}.csv", index=False)
    (out / f"verdict_{tag}.txt").write_text(verdict + "\n")
    print(f"\nsalvo em {out}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", choices=list(_ROIS), default="cc400")
    ap.add_argument("--strategy", default="nofilt_noglobal")
    ap.add_argument("--n-jobs", type=int, default=-1)
    a = ap.parse_args()
    main(atlas=a.atlas, strategy=a.strategy, n_jobs=a.n_jobs)
