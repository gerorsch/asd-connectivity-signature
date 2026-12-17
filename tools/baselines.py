"""
Static-FC baselines (PR-10 seed) — SVM-RBF and MLP, writing per-subject predictions to the
canonical store so they are paired-comparable with MOSAIC-v2 (DeLong / Nadeau-Bengio).

Static FC = one Pearson FC over the full series -> upper-triangle vector (6670 feats for AAL-116).
"""
from __future__ import annotations

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from tools.data_loader import GLOBAL_SITES
from tools.harmonization import harmonize_loso
from tools.loso import loso_splits, assert_no_site_leakage
from tools.store import PredictionStore
from tools.windowed import WindowedABIDE

_HARM_SUFFIX = {"none": "", "leakfree": "_combat", "leaky": "_combatleaky"}


def static_fc(samples, num_rois):
    iu = np.triu_indices(num_rois, k=1)
    X = []
    with np.errstate(invalid="ignore", divide="ignore"):
        for s in samples:
            c = np.nan_to_num(np.corrcoef(s), nan=0.0, posinf=1.0, neginf=-1.0)
            X.append(c[iu].astype(np.float32))
    return np.asarray(X, dtype=np.float32)


def _clf(method, seed):
    if method == "svm":
        return SVC(kernel="rbf", C=1.0, gamma="scale")
    return MLPClassifier(hidden_layer_sizes=(128,), max_iter=300,
                         early_stopping=True, random_state=seed)


def run_baselines(abide_root, store: PredictionStore, methods=("svm", "mlp"),
                  seeds=(42, 1337, 2025, 7, 99), sites=None, num_rois=116, harmonize="none"):
    """LOSO over sites x seeds for each baseline; append predictions to the store.

    harmonize in {none, leakfree, leaky}: leakage-free ComBat (PR-04) is fit on the train sites
    and applied to the held-out site from its own features; 'leaky' fits on all sites (demo of the
    inflated gap). Site harmonization is unsupervised (no covariate) — leakage-free under LOSO.
    """
    sites = list(sites or GLOBAL_SITES)
    ds = WindowedABIDE(abide_root, sites, window_len=10_000, stride=10_000)  # full-series
    X = static_fc(ds.samples, num_rois)
    y = np.asarray(ds.sample_labels, dtype=np.int64)
    site = np.asarray([GLOBAL_SITES[i] for i in ds.sample_site_ids])
    fids = np.asarray(ds.sample_file_ids)
    suffix = _HARM_SUFFIX[harmonize]

    for method in methods:
        for test_site, train_sites in loso_splits(sites):
            assert_no_site_leakage(train_sites, test_site)
            tr, te = site != test_site, site == test_site
            if te.sum() == 0 or len(np.unique(y[te])) < 2:
                continue
            Xtr, Xte = (X[tr], X[te]) if harmonize == "none" else harmonize_loso(
                X[tr], site[tr], X[te], site[te], mode=harmonize)
            for seed in seeds:
                pipe = make_pipeline(StandardScaler(), _clf(method, seed))
                pipe.fit(Xtr, y[tr])
                scores = (pipe.decision_function(Xte) if method == "svm"
                          else pipe.predict_proba(Xte)[:, 1])
                # normalize svm scores to [0,1] for store consistency (monotone -> AUC unchanged)
                if method == "svm":
                    s = scores
                    rng_s = float(np.ptp(s))
                    scores = (s - s.min()) / (rng_s + 1e-9) if rng_s > 0 else np.full_like(s, 0.5)
                store.append(method + suffix, test_site, seed, fids[te].tolist(),
                             scores.tolist(), y[te].tolist())
        print(f"[{method}{suffix}] done LOSO over {len(sites)} sites x {len(seeds)} seeds -> store")
