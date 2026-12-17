"""Gate barato p/ o pathway demográfico (#3): demografia adiciona sinal INCREMENTAL ao linear, por concatenação?

Se nem concatenar age/sex ao FC ajuda o logreg LOSO, um GRAFO populacional sobre demografia certamente não ajuda
(e ainda sofre transdutividade sob LOSO). Necessário-condição antes de construir o pathway populacional.

  python -m sigma.experiments.diag_demo_gate --atlas cc200
"""
from __future__ import annotations

import argparse
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from sigma import config
from sigma.eval.loso import loso_splits
from sigma.experiments.braingnn_data import build_connectomes
from sigma.experiments.roiseries import load_roiseries

_ROIS = {"cc200": ("rois_cc200", "_rois_cc200.1D"), "cc400": ("rois_cc400", "_rois_cc400.1D")}


def _loso(X, y, sites, splits, C=0.01):
    allp, ally, foldauc = [], [], []
    for test_site, train_sites in splits:
        tr = np.where(np.isin(sites, list(train_sites)))[0]
        te = np.where(sites == test_site)[0]
        sc = StandardScaler().fit(X[tr])
        clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(sc.transform(X[tr]), y[tr])
        p = clf.predict_proba(sc.transform(X[te]))[:, 1]
        allp.extend(p.tolist()); ally.extend(y[te].tolist())
        if len(set(y[te].tolist())) > 1:
            foldauc.append(roc_auc_score(y[te], p))
    allp, ally = np.array(allp), np.array(ally)
    return dict(pooled=roc_auc_score(ally, allp), mean_fold=float(np.mean(foldauc)),
                acc=accuracy_score(ally, (allp >= 0.5).astype(int)))


def main(atlas="cc200", strategy="filt_global"):
    sub, suffix = _ROIS[atlas]
    data = load_roiseries(str(config.DATA_ROOT / "ABIDE_I" / "cpac" / strategy / sub),
                          str(config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv"),
                          suffix, fd_thresh=config.FD_THRESH)
    y, sites = data["y"], data["sites"]
    age = data["age"].astype(np.float32); sex = (data["sex"] == 2).astype(np.float32)
    fc, _ = build_connectomes(data["ts"], tag=f"{atlas}_{strategy}")
    iu = np.triu_indices(fc.shape[1], k=1)
    FC = np.nan_to_num(fc[:, iu[0], iu[1]])
    splits = loso_splits(sorted(set(sites)))
    # z-score demografia (age varia muito; sex binário)
    dem = np.stack([(age - age.mean()) / (age.std() + 1e-8), sex], 1)
    variants = {"FC": FC, "FC+sex": np.hstack([FC, sex[:, None]]),
                "FC+age": np.hstack([FC, dem[:, :1]]), "FC+age+sex": np.hstack([FC, dem]),
                "demografia só": dem}
    print(f"[setup] {atlas}: {len(y)} suj · {len(splits)} folds\n")
    print(f"{'variante':<16} {'pooled':>8} {'mean-fold':>10} {'acc':>7}")
    print("-" * 44)
    for name, X in variants.items():
        r = _loso(X, y, sites, splits)
        print(f"{name:<16} {r['pooled']:>8.3f} {r['mean_fold']:>10.3f} {r['acc']:>7.3f}", flush=True)
    print("\nCRITÉRIO: se FC+age+sex nao > FC, demografia nao soma → pathway populacional #3 injustificado.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", choices=list(_ROIS), default="cc200")
    ap.add_argument("--strategy", default="filt_global")
    t0 = time.time()
    main(**vars(ap.parse_args()))
    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)
