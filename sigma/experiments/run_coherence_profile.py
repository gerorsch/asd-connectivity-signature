"""Profiling de ARESTA ESPECTRAL (coerência/fase por banda) — porta GATE-1: carrega sinal ALÉM da FC de Pearson?

Motivação (George): superar o teto exige SINAL NOVO, não menos site (site é ortogonal ao dx, já removível a
custo zero via ComBat). Pearson-FC = acoplamento LINEAR de LAG-ZERO. Coerência resolvida em frequência e,
sobretudo, a COERÊNCIA IMAGINÁRIA (ImCoh, Nolte 2004) capturam acoplamento DEFASADO que o Pearson descarta.

Antes de qualquer GNN espectral, o mesmo portão barato que matou o edge-native: a representação bate/soma à FC?
Por família de aresta → logreg LOSO → dx pooled/mean-fold vs Pearson (~0.724) + site_effect_score (recuperação
de site). CRITÉRIO: se ImCoh/banda NÃO superar nem SOMAR a Pearson, a GNN espectral não se justifica.

Detalhes honestos: (1) TR por sujeito NÃO está no CSV → tabela site→TR dos protocolos ABIDE (bandas em Hz por
sujeito). (2) coerência por MÉDIA EM FREQUÊNCIA (FFT da série completa + média dos cross-espectros na banda) —
robusta a T variável (78–296) e sites curtos, sem o problema de resolução do Welch. (3) dados são filt_global
(bandpass 0.01–0.1 Hz) → sub-bandas úteis = slow-5 (0.01–0.027) e slow-4 (0.027–0.073).

  python -m sigma.experiments.run_coherence_profile --atlas cc200                 # completo (CPU, paralelo)
  python -m sigma.experiments.run_coherence_profile --atlas cc200 --n-subjects 80 # smoke
"""
from __future__ import annotations

import argparse
import time

import numpy as np
from joblib import Parallel, delayed
from scipy.signal import detrend, get_window

from sigma import config
from sigma.eval.loso import loso_splits
from sigma.experiments.diag_edge_ladder import _logreg_loso
from sigma.experiments.roiseries import load_roiseries

from tools.harmonization import site_effect_score

# TR (s) por site — protocolos documentados do ABIDE I. Usado só p/ mapear bins FFT → Hz.
SITE_TR = {"CALTECH": 2.0, "CMU": 2.0, "KKI": 2.5, "LEUVEN_1": 1.6667, "LEUVEN_2": 1.6667,
           "MAX_MUN": 3.0, "NYU": 2.0, "OHSU": 2.5, "OLIN": 1.5, "PITT": 1.5, "SBL": 2.2,
           "SDSU": 2.0, "STANFORD": 2.0, "TRINITY": 2.0, "UCLA_1": 3.0, "UCLA_2": 3.0,
           "UM_1": 2.0, "UM_2": 2.0, "USM": 2.0, "YALE": 2.0}

_ROIS = {"cc200": ("rois_cc200", "_rois_cc200.1D"), "cc400": ("rois_cc400", "_rois_cc400.1D")}
BANDS = {"broad": (0.01, 0.10), "slow5": (0.01, 0.027), "slow4": (0.027, 0.073)}


def _spectral_edges(ts, tr):
    """ts (T,N) → dict de vetores de aresta (triângulo sup) por família espectral.

    FFT da série completa (Hann+detrend) → cross-espectro por freq → média EM FREQUÊNCIA na banda:
      MSC (coerência mag²)  = |Σ_band Sxy|² / (Σ_band Sxx · Σ_band Syy)   — resolvida em banda
      ImCoh (coer. imag.)   =  Im(Σ_band Sxy) / sqrt(Σ_band Sxx · Σ_band Syy) — só acoplamento DEFASADO
    """
    T, N = ts.shape
    z = (ts - ts.mean(0)) / (ts.std(0) + 1e-8)
    w = get_window("hann", T)[:, None]
    X = np.fft.rfft(detrend(z, axis=0) * w, axis=0)          # (F, N) complexo
    freqs = np.fft.rfftfreq(T, d=tr)
    P = (np.abs(X) ** 2)                                       # (F, N) auto-potência por freq
    iu = np.triu_indices(N, k=1)
    out = {}
    for name, (lo, hi) in BANDS.items():
        m = (freqs >= lo) & (freqs < hi)
        if m.sum() < 2:                                        # banda sem bins suficientes p/ este TR/T
            out[f"coh_{name}"] = np.zeros(len(iu[0]), np.float32)
            if name == "broad":
                out["imcoh_broad"] = np.zeros(len(iu[0]), np.float32)
            continue
        Xb = X[m]                                             # (Fb, N)
        Sxy = np.einsum("fi,fj->ij", Xb, Xb.conj())          # (N,N) cross-espectro somado na banda
        Pb = P[m].sum(0)                                      # (N,) auto-potência somada na banda
        denom = np.sqrt(np.outer(Pb, Pb)) + 1e-12
        msc = (np.abs(Sxy) ** 2) / (np.outer(Pb, Pb) + 1e-12)
        out[f"coh_{name}"] = msc[iu].astype(np.float32)
        if name == "broad":
            out["imcoh_broad"] = (np.imag(Sxy) / denom)[iu].astype(np.float32)
    return out


def _pearson_edges(ts):
    z = (ts - ts.mean(0)) / (ts.std(0) + 1e-8)
    fc = np.corrcoef(z.T)
    iu = np.triu_indices(fc.shape[0], k=1)
    return fc[iu].astype(np.float32)


def run(atlas="cc200", strategy="filt_global", n_subjects=0, n_jobs=-1, C=0.01):
    sub, suffix = _ROIS[atlas]
    data = load_roiseries(str(config.DATA_ROOT / "ABIDE_I" / "cpac" / strategy / sub),
                          str(config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv"),
                          suffix, fd_thresh=config.FD_THRESH)
    ts_list, y, sites = data["ts"], data["y"], data["sites"]
    if n_subjects:
        ts_list, y, sites = ts_list[:n_subjects], y[:n_subjects], sites[:n_subjects]
    trs = np.array([SITE_TR[s] for s in sites])
    print(f"[setup] {atlas}/{strategy}: {len(y)} suj · extraindo espectral (n_jobs={n_jobs})...", flush=True)

    feats = Parallel(n_jobs=n_jobs)(delayed(_spectral_edges)(ts, tr) for ts, tr in zip(ts_list, trs))
    pear = np.stack([_pearson_edges(ts) for ts in ts_list])
    fams = {"pearson": pear}
    for k in feats[0]:
        fams[k] = np.stack([f[k] for f in feats])
    fams["pearson+imcoh"] = np.hstack([fams["pearson"], fams["imcoh_broad"]])   # sinal INCREMENTAL?

    splits = loso_splits(sorted(set(sites)))
    print(f"\n{'família':<16} {'pooled':>8} {'mean-fold':>10} {'acc':>7} {'site-acc':>9}   (Pearson-ref ~0.72)")
    print("-" * 62)
    order = ["pearson", "coh_broad", "coh_slow5", "coh_slow4", "imcoh_broad", "pearson+imcoh"]
    for name in order:
        X = np.nan_to_num(fams[name])
        r = _logreg_loso(X, y, sites, splits, None, C=C)
        se = site_effect_score(X, sites)
        print(f"{name:<16} {r['pooled']:>8.3f} {r['mean_fold']:>10.3f} {r['acc']:>7.3f} {se:>9.3f}", flush=True)
    print(f"\nsite-acc chance ≈ {1/len(set(sites)):.3f}. CRITÉRIO: coh/imcoh só justifica GNN se dx > ou "
          f"pearson+imcoh > pearson.", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", choices=list(_ROIS), default="cc200")
    ap.add_argument("--strategy", default="filt_global")
    ap.add_argument("--n-subjects", dest="n_subjects", type=int, default=0)
    ap.add_argument("--n-jobs", dest="n_jobs", type=int, default=-1)
    ap.add_argument("--C", type=float, default=0.01)
    t0 = time.time()
    run(**vars(ap.parse_args()))
    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)
