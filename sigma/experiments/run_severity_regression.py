"""Regressão FC → severidade ADOS sob LOSO (dimensional): a FC prediz severidade CONTÍNUA (mesmo sem subtipos)?

Só ASD. Alvos: ADOS_TOTAL / ADOS_SOCIAL / ADOS_STEREO_BEHAV(RRB). Ridge leakage-free (scaler+RidgeCV no treino) →
prediz site held-out. Métrica = Spearman POOLED (pred×true) + R². Controles honestos:
  - demo (idade+sexo+FIQ): a FC bate o baseline demográfico? (senão, "predição" é só confound)
  - FC+ComBat: harmonizar site muda? · FC+demo: complementar?
  - PERMUTAÇÃO (shuffle do true): r é acima do acaso?
CRITÉRIO: FC-Ridge Spearman > demo E permutação p<0.05 = biomarcador dimensional (POSITIVO).

  python -m sigma.experiments.run_severity_regression --atlas cc200
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

from sigma import config
from sigma.eval.loso import loso_splits
from sigma.experiments.braingnn_data import build_connectomes
from sigma.experiments.roiseries import load_roiseries

from tools.harmonization import harmonize_loso

_ROIS = {"cc200": ("rois_cc200", "_rois_cc200.1D"), "cc400": ("rois_cc400", "_rois_cc400.1D")}
_TARGETS = ["ADOS_TOTAL", "ADOS_SOCIAL", "ADOS_STEREO_BEHAV"]


def _loso_reg(X, t, sites, splits, harmonize=False):
    """Ridge LOSO leakage-free → predições pooled do held-out. Retorna (pred, true) alinhados."""
    allp, allt = [], []
    for test_site, train_sites in splits:
        tr = np.where(np.isin(sites, list(train_sites)))[0]
        te = np.where(sites == test_site)[0]
        if len(te) == 0 or not np.isfinite(t[tr]).any():
            continue
        Xtr, Xte = X[tr], X[te]
        if harmonize:
            Xtr, Xte = harmonize_loso(Xtr, sites[tr], Xte, sites[te], mode="leakfree")
        sc = StandardScaler().fit(Xtr)
        m = RidgeCV(alphas=[1e1, 1e2, 1e3, 1e4, 1e5]).fit(sc.transform(Xtr), t[tr])
        allp.extend(m.predict(sc.transform(Xte)).tolist()); allt.extend(t[te].tolist())
    return np.array(allp), np.array(allt)


def _perm_p(pred, true, n=5000):
    r = spearmanr(pred, true).statistic
    rng = np.random.default_rng(0)
    null = [spearmanr(pred, rng.permutation(true)).statistic for _ in range(n)]
    return r, float((np.abs(null) >= abs(r)).mean())


def main(atlas="cc200", strategy="filt_global"):
    sub, suffix = _ROIS[atlas]
    pheno = str(config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv")
    data = load_roiseries(str(config.DATA_ROOT / "ABIDE_I" / "cpac" / strategy / sub), pheno, suffix,
                          fd_thresh=config.FD_THRESH)
    y, sites, fids, age, sex = data["y"], data["sites"], data["fids"], data["age"], data["sex"]
    fc, _ = build_connectomes(data["ts"], tag=f"{atlas}_{strategy}")
    iu = np.triu_indices(fc.shape[1], k=1)
    FC = np.nan_to_num(fc[:, iu[0], iu[1]])
    ph = pd.read_csv(pheno).set_index("FILE_ID")
    fiq = np.array([pd.to_numeric(ph.loc[f, "FIQ"], errors="coerce") if f in ph.index else np.nan
                    for f in fids], float); fiq[fiq <= -1000] = np.nan

    a = np.where(y == 1)[0]                                    # só ASD
    FCa, sites_a, age_a, sex_a, fiq_a = FC[a], sites[a], age[a], sex[a], fiq[a]
    DEMO = np.column_stack([np.nan_to_num(age_a), (sex_a == 2).astype(float), np.nan_to_num(fiq_a, nan=np.nanmean(fiq_a))])
    for tgt in _TARGETS:
        t = np.array([pd.to_numeric(ph.loc[fids[i], tgt], errors="coerce") if fids[i] in ph.index else np.nan
                      for i in a], float); t[t <= -1000] = np.nan
        m = np.isfinite(t)
        Xf, Xd, tt, ss = FCa[m], DEMO[m], t[m], sites_a[m]
        splits = loso_splits(sorted(set(ss.tolist())))
        print(f"\n=== {tgt} · n={m.sum()} ASD · {len(set(ss))} sites (média {np.nanmean(tt):.1f}) ===", flush=True)
        print(f"{'modelo':<16} {'Spearman':>9} {'perm-p':>8} {'R²':>7}")
        print("-" * 44)
        for name, X, harm in [("demo(idade+sexo+IQ)", Xd, False), ("FC", Xf, False),
                              ("FC+ComBat", Xf, True)]:
            p, tr = _loso_reg(X, tt, ss, splits, harmonize=harm)
            r, pp = _perm_p(p, tr)
            print(f"{name:<16} {r:>9.3f} {pp:>8.3f} {r2_score(tr, p):>7.3f}", flush=True)
        # FC + demo concatenado
        p, tr = _loso_reg(np.hstack([Xf, Xd]), tt, ss, splits)
        r, pp = _perm_p(p, tr)
        print(f"{'FC+demo':<16} {r:>9.3f} {pp:>8.3f} {r2_score(tr, p):>7.3f}", flush=True)
    print(f"\nCRITÉRIO: FC-Spearman > demo E perm-p<0.05 = FC prediz severidade além de confound (POSITIVO dimensional).",
          flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", choices=list(_ROIS), default="cc200")
    ap.add_argument("--strategy", default="filt_global")
    t0 = time.time()
    main(**vars(ap.parse_args()))
    print(f"\n[done] {time.time()-t0:.0f}s", flush=True)
