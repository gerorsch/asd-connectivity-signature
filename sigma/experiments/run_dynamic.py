"""Testa o ramo TEMPORAL no sentido do MOSAIC: FC dinâmica (janelas) vs FC estática, sob LOSO +
harmonização + DeLong. Pergunta: a dinâmica (dFC) adiciona sinal diagnóstico sobre a FC estática?

Uso: python -m sigma.experiments.run_dynamic --atlas cc400 --strategy nofilt_noglobal
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import joblib

from sigma import config
from sigma.experiments.roiseries import load_roiseries
from sigma.experiments.extract import FeatureExtractionTools
from sigma.features.dynamic_fc import DynamicFcFeatureTools
from sigma.experiments.harmonize import HarmonizationTools
from sigma.eval.stats import delong_roc_test

_ROIS = {"cc400": ("rois_cc400", "_rois_cc400.1D"), "cc200": ("rois_cc200", "_rois_cc200.1D")}


def _dfc_cached(ts_list, tag, win, step, n_jobs):
    cache = config.OUTPUTS / "cache" / f"dfc_{tag}_w{win}s{step}.npy"
    if cache.exists():
        return np.load(cache)
    dt = DynamicFcFeatureTools(win=win, step=step)
    X = np.stack(joblib.Parallel(n_jobs=n_jobs, verbose=5)(
        joblib.delayed(dt.dfc_std)(ts) for ts in ts_list)).astype(np.float32)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, X)
    return X


def main(atlas="cc400", strategy="nofilt_noglobal", win=40, step=20, n_jobs=-1):
    config.setup_determinism()
    sub, suffix = _ROIS[atlas]
    tag = f"{atlas}_{strategy}"
    rois_dir = str(config.DATA_ROOT / "ABIDE_I" / "cpac" / strategy / sub)
    pheno = str(config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv")

    print(f"[1/3] {tag}: séries + FC estática (cache) + dFC (janela {win}/{step}) ...")
    data = load_roiseries(rois_dir, pheno, suffix, fd_thresh=config.FD_THRESH)
    ext = FeatureExtractionTools(data_dir="-", cache_dir=str(config.OUTPUTS / "cache"), n_jobs=n_jobs)
    static = ext.extract_families(data["ts"], tag=tag)["FC"]
    dfc = _dfc_cached(data["ts"], tag, win, step, n_jobs)
    combo = np.hstack([static, dfc])
    y, sites = data["y"], data["sites"]
    print(f"      static {static.shape} | dFC {dfc.shape} | combo {combo.shape}")

    substrates = {"static_FC": static, "dFC_std": dfc, "static+dFC": combo}
    ht = HarmonizationTools(seed=config.SEED)

    print("[2/3] dx-AUC LOSO + site-AUC por substrato (none e leakfree) ...")
    out, probs = {}, {}
    for name, X in substrates.items():
        r = ht.evaluate(X, y, sites, modes=("none", "leakfree"))
        out[name] = r
        probs[name] = {"none": r["none"]["probs"], "leakfree": r["leakfree"]["probs"]}
        print(f"  {name:12s} none: dx={r['none']['dx_auc']:.3f} site={r['none']['site_auc']:.3f} | "
              f"leakfree: dx={r['leakfree']['dx_auc']:.3f} site={r['leakfree']['site_auc']:.3f}")

    print("\n[3/3] DeLong (dinâmica vs estática, mesmos sujeitos):")
    for mode in ("none", "leakfree"):
        for name in ("dFC_std", "static+dFC"):
            _, _, _, p = delong_roc_test(y, probs["static_FC"][mode], probs[name][mode])
            d = out[name][mode]["dx_auc"] - out["static_FC"][mode]["dx_auc"]
            print(f"  [{mode:8s}] {name:11s} vs static_FC: Δdx={d:+.3f}  DeLong p={p:.4f}")

    outdir = config.OUTPUTS / "dynamic"; outdir.mkdir(parents=True, exist_ok=True)
    import pandas as pd
    rows = {n: {f"{m}_{k}": out[n][m][k] for m in ("none", "leakfree") for k in ("dx_auc", "site_auc")}
            for n in substrates}
    pd.DataFrame(rows).T.to_csv(outdir / f"dynamic_{tag}.csv")
    print(f"\nsalvo em {outdir}/dynamic_{tag}.csv")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", choices=list(_ROIS), default="cc400")
    ap.add_argument("--strategy", default="nofilt_noglobal")
    ap.add_argument("--win", type=int, default=40)
    ap.add_argument("--step", type=int, default=20)
    ap.add_argument("--n-jobs", type=int, default=-1)
    a = ap.parse_args()
    main(atlas=a.atlas, strategy=a.strategy, win=a.win, step=a.step, n_jobs=a.n_jobs)
