"""Roda o PCA-sweep sob LOSO na FC do cc400 + DeLong de cada dim vs FC-completa, e o site-AUC do
latente (ilustra que compressão por reconstrução NÃO remove site).

Uso: python -m sigma.experiments.run_pca_sweep --atlas cc400 --strategy nofilt_noglobal
"""
from __future__ import annotations

import argparse

import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from sigma import config
from sigma.experiments.roiseries import load_roiseries
from sigma.experiments.extract import FeatureExtractionTools
from sigma.experiments.latent_sweep import LatentSweepTools
from sigma.eval.profiling import ProfileTools
from sigma.eval.stats import delong_roc_test

_ROIS = {"cc400": ("rois_cc400", "_rois_cc400.1D"), "cc200": ("rois_cc200", "_rois_cc200.1D")}
DIMS = [10, 30, 50, 100, 200, 400]


def main(atlas="cc400", strategy="nofilt_noglobal", n_jobs=-1):
    config.setup_determinism()
    sub, suffix = _ROIS[atlas]
    tag = f"{atlas}_{strategy}"
    rois_dir = str(config.DATA_ROOT / "ABIDE_I" / "cpac" / strategy / sub)
    pheno = str(config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv")

    print(f"[1/3] {tag}: FC + y/sites ...")
    data = load_roiseries(rois_dir, pheno, suffix, fd_thresh=config.FD_THRESH)
    ext = FeatureExtractionTools(data_dir="-", cache_dir=str(config.OUTPUTS / "cache"), n_jobs=n_jobs)
    FC = ext.extract_families(data["ts"], tag=tag)["FC"]
    y, sites = data["y"], data["sites"]
    print(f"      FC {FC.shape}")

    print(f"[2/3] PCA-sweep LOSO (leakage-free) dims={DIMS} + full ...")
    res = LatentSweepTools(seed=config.SEED).sweep(FC, y, sites, DIMS)
    full_auc, full_probs = res["full"]

    print("[3/3] resultados:\n")
    print(f"  {'latente':>8}  {'dx-AUC':>7}  {'Δvs full':>8}  {'DeLong p':>8}  {'site-AUC(latente)':>17}")
    pt = ProfileTools(seed=config.SEED)
    rows = []
    for key in ["full"] + DIMS:
        auc, probs = res[key]
        if key == "full":
            print(f"  {'full':>8}  {auc:7.3f}  {'—':>8}  {'—':>8}  {pt.site_auc(FC, sites):17.3f}")
            rows.append(("full", auc, np.nan, np.nan))
            continue
        _, _, _, p = delong_roc_test(y, full_probs, probs)
        d = auc - full_auc
        # site-AUC do latente PCA (full-data, só p/ ilustrar retenção de site)
        Z = PCA(n_components=key, random_state=config.SEED).fit_transform(
            StandardScaler().fit_transform(FC))
        print(f"  {key:8d}  {auc:7.3f}  {d:+8.3f}  {p:8.4f}  {pt.site_auc(Z, sites):17.3f}")
        rows.append((str(key), auc, d, p))

    best = max(DIMS, key=lambda k: res[k][0])
    verdict = ("HEADROOM: alguma dim latente bate a FC-completa → vale construir AE não-linear"
               if res[best][0] > full_auc + 0.005 else
               "SEM HEADROOM: nenhuma compressão linear supera a FC-completa → AE não-linear improvável")
    print("\n" + "=" * 76 + f"\n{verdict}\n  best={best} ({res[best][0]:.3f}) vs full ({full_auc:.3f})\n" + "=" * 76)

    out = config.OUTPUTS / "latent"; out.mkdir(parents=True, exist_ok=True)
    import pandas as pd
    pd.DataFrame(rows, columns=["latent", "dx_auc", "delta", "delong_p"]).to_csv(
        out / f"pca_sweep_{tag}.csv", index=False)
    (out / f"verdict_{tag}.txt").write_text(verdict + "\n")
    print(f"\nsalvo em {out}/")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", choices=list(_ROIS), default="cc400")
    ap.add_argument("--strategy", default="nofilt_noglobal")
    ap.add_argument("--n-jobs", type=int, default=-1)
    a = ap.parse_args()
    main(atlas=a.atlas, strategy=a.strategy, n_jobs=a.n_jobs)
