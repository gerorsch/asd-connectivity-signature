"""Direção B — experimento de harmonização sob LOSO sobre a FC do cc400 (já cacheada).

Mede, para {none, leakfree, leaky}: dx-AUC LOSO + site-AUC residual, no plano site×dx. DeLong
pareado (leakfree vs none) testa se a harmonização muda o diagnóstico significativamente.

Uso: python -m sigma.experiments.run_harmonization --atlas cc400 --strategy nofilt_noglobal
"""
from __future__ import annotations

import argparse

import numpy as np

from sigma import config
from sigma.experiments.roiseries import load_roiseries
from sigma.experiments.extract import FeatureExtractionTools
from sigma.experiments.harmonize import HarmonizationTools, MODES
from sigma.eval.stats import delong_roc_test, bootstrap_ci
from sigma.eval.figures import FigureTools

_ROIS = {"cc400": ("rois_cc400", "_rois_cc400.1D"), "cc200": ("rois_cc200", "_rois_cc200.1D")}


def main(atlas="cc400", strategy="nofilt_noglobal", n_jobs=-1):
    config.setup_determinism()
    sub, suffix = _ROIS[atlas]
    tag = f"{atlas}_{strategy}"
    rois_dir = str(config.DATA_ROOT / "ABIDE_I" / "cpac" / strategy / sub)
    pheno = str(config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv")

    print(f"[1/3] {tag}: carregando y/sites + FC cacheada ...")
    data = load_roiseries(rois_dir, pheno, suffix, fd_thresh=config.FD_THRESH)
    ext = FeatureExtractionTools(data_dir="-", cache_dir=str(config.OUTPUTS / "cache"), n_jobs=n_jobs)
    FC = ext.extract_families(data["ts"], tag=tag)["FC"]
    print(f"      FC {FC.shape} | sujeitos {len(data['y'])} | sites {len(set(data['sites']))}")

    print("[2/3] harmonização LOSO {none, leakfree, leaky} ...")
    res = HarmonizationTools(seed=config.SEED).evaluate(FC, data["y"], data["sites"], modes=MODES)

    print("[3/3] resultados (plano site-AUC × dx-AUC LOSO):\n")
    print(f"  {'modo':10s} {'dx-AUC':>8} {'site-AUC':>9}")
    for m in MODES:
        print(f"  {m:10s} {res[m]['dx_auc']:8.3f} {res[m]['site_auc']:9.3f}")

    # DeLong pareado: leakfree vs none (mesmos sujeitos) → (auc_a, auc_b, z, p)
    _, _, _, p_delong = delong_roc_test(
        res["none"]["labels"], res["none"]["probs"], res["leakfree"]["probs"])
    d = res["leakfree"]["dx_auc"] - res["none"]["dx_auc"]
    print(f"\n  Δdx-AUC (leakfree−none) = {d:+.3f} | DeLong p = {p_delong:.4f}")
    print(f"  Δsite-AUC (leakfree−none) = {res['leakfree']['site_auc']-res['none']['site_auc']:+.3f}")

    out = config.OUTPUTS / "harmonization"
    out.mkdir(parents=True, exist_ok=True)
    import pandas as pd
    df = pd.DataFrame({m: {"dx_auc": res[m]["dx_auc"], "site_auc": res[m]["site_auc"]} for m in MODES}).T
    df.to_csv(out / f"harmon_{tag}.csv")
    # reusa o plano de perfilamento: cada MODO é um "ponto" (site_auc × dx_auc)
    plane = df.rename(columns={"site_auc": "site_auc", "dx_auc": "loso_dx_auc"})
    FigureTools.profiling_plane(plane[["site_auc", "loso_dx_auc"]], out / f"plane_{tag}.png")
    (out / f"harmon_{tag}.txt").write_text(
        df.round(4).to_string() + f"\n\nDeLong p(leakfree vs none)={p_delong:.4f}  Δdx={d:+.4f}\n")
    print(f"\nsalvos em {out}/")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", choices=list(_ROIS), default="cc400")
    ap.add_argument("--strategy", default="nofilt_noglobal")
    ap.add_argument("--n-jobs", type=int, default=-1)
    a = ap.parse_args()
    main(atlas=a.atlas, strategy=a.strategy, n_jobs=a.n_jobs)
