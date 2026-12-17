"""Pipeline de extração: func_preproc → Schaefer-400 → famílias de features (FORMA/AMPLITUDE/FC).

Tudo cacheado em disco (parcelação e features rodam UMA vez). Extração de features é paralela
(joblib) — fooof/DFA por ROI é caro. O download de func_preproc é PESADO (4D por sujeito).
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import joblib

from sigma.data.abide import AbideDataTools
from sigma.features.intra_roi import IntraRoiFeatureTools
from sigma.features.fc import FcFeatureTools


class FeatureExtractionTools:
    def __init__(self, data_dir: str, cache_dir: str, tr: float = 2.0,
                 fd_thresh: float = 0.2, n_jobs: int = -1):
        self.data_dir = data_dir
        self.cache = Path(cache_dir)
        self.cache.mkdir(parents=True, exist_ok=True)
        self.tr = tr
        self.fd_thresh = fd_thresh
        self.n_jobs = n_jobs
        self.abide = AbideDataTools(fd_thresh=fd_thresh)

    # ── Download + parcelação (cacheado) ─────────────────────────────────────
    def build_timeseries(self, n_subjects: Optional[int] = None, **fetch_kw) -> dict:
        cache_file = self.cache / f"ts_{n_subjects or 'all'}.pkl"
        if cache_file.exists():
            return joblib.load(cache_file)

        from nilearn import datasets
        bunch = datasets.fetch_abide_pcp(
            data_dir=self.data_dir, n_subjects=n_subjects, pipeline="cpac",
            band_pass_filtering=False, global_signal_regression=False,
            derivatives=["func_preproc"], quality_checked=True, **fetch_kw)

        pheno = bunch.phenotypic
        funcs = bunch.func_preproc
        masker = self.abide.make_masker()                  # Schaefer-400, fit uma vez

        def _parcellate(f):
            try:
                return masker.fit_transform(f).astype(np.float32)   # (T, 400)
            except Exception:
                return None

        ts_list = joblib.Parallel(n_jobs=self.n_jobs, verbose=5)(
            joblib.delayed(_parcellate)(f) for f in funcs)

        y = (np.asarray(pheno["DX_GROUP"]) == 1).astype(int)   # ASD=1
        sites = np.asarray([str(s) for s in pheno["SITE_ID"]])
        fd = np.asarray(pheno["func_mean_fd"], dtype=float)

        keep = [i for i, t in enumerate(ts_list) if t is not None and fd[i] < self.fd_thresh]
        out = dict(ts=[ts_list[i] for i in keep], y=y[keep], sites=sites[keep], fd=fd[keep])
        joblib.dump(out, cache_file)
        return out

    # ── Famílias de features (cacheado, paralelo) ────────────────────────────
    def extract_families(self, ts_list, tag: str = "all") -> dict:
        cache_file = self.cache / f"feats_{tag}.npz"
        if cache_file.exists():
            d = np.load(cache_file)
            return {k: d[k] for k in d.files}

        intra = IntraRoiFeatureTools(tr=self.tr)
        fc = FcFeatureTools()

        def _one(ts):
            N = ts.shape[1]
            shape = np.stack([intra.shape_vector(ts[:, n]) for n in range(N)])      # (N, Ff)
            amp = np.stack([intra.amplitude_vector(ts[:, n]) for n in range(N)])    # (N, Fa)
            fcv = fc.vectorize(fc.fc_matrix(ts))                                    # (vec,)
            return shape, amp, fcv

        res = joblib.Parallel(n_jobs=self.n_jobs, verbose=5)(
            joblib.delayed(_one)(ts) for ts in ts_list)
        FORMA = np.stack([r[0] for r in res]).astype(np.float32)      # (S, N, Ff)
        AMPLITUDE = np.stack([r[1] for r in res]).astype(np.float32)  # (S, N, Fa)
        FC = np.stack([r[2] for r in res]).astype(np.float32)         # (S, vec)
        np.savez_compressed(cache_file, FORMA=FORMA, AMPLITUDE=AMPLITUDE, FC=FC)
        return dict(FORMA=FORMA, AMPLITUDE=AMPLITUDE, FC=FC)
