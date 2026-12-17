"""Lições do paper Almuqhim & Saeed: harmonização (ComBat vs AE) medida sob LOSO em AUC + ACURÁCIA +
site-residual. Demonstra a decomposição: harmonização melhora CALIBRAÇÃO (acurácia), não DISCRIMINAÇÃO
(AUC). Classificador linear (demonstrador que discrimina; o GNN underfitta).

Uso: python -m sigma.experiments.run_harmon_ae --atlas cc400 --strategy nofilt_noglobal
"""
from __future__ import annotations

import argparse

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, accuracy_score

from sigma import config
from sigma.experiments.roiseries import load_roiseries
from sigma.experiments.extract import FeatureExtractionTools
from sigma.eval.loso import loso_splits
from sigma.eval.profiling import ProfileTools
from sigma.eval.stats import delong_roc_test
from sigma.models.autoencoder import fit_transform_ae
from sigma._reuse import ensure_reuse_on_path

ensure_reuse_on_path()
from tools.harmonization import harmonize_loso  # noqa: E402

_ROIS = {"cc400": ("rois_cc400", "_rois_cc400.1D"), "cc200": ("rois_cc200", "_rois_cc200.1D")}
REPS = ["raw", "combat", "ae", "sae"]


def _clf():
    return LogisticRegression(max_iter=2000, class_weight="balanced")


def _rep_features(rep, Xtr_raw, Xte_raw, sites_tr, sites_te, device):
    """Representação leakage-free do fold para cada método de harmonização."""
    if rep == "raw":
        return Xtr_raw, Xte_raw
    if rep == "combat":
        return harmonize_loso(Xtr_raw, sites_tr, Xte_raw, sites_te, mode="leakfree")
    # AE/SAE: treina no treino, projeta treino+teste no latente
    variant = "ae" if rep == "ae" else "sae"
    X_all = np.vstack([Xtr_raw, Xte_raw])
    Z = fit_transform_ae(Xtr_raw, X_all, variant=variant, latent_dim=64, hidden=256,
                         epochs=100, device=device)
    return Z[:len(Xtr_raw)], Z[len(Xtr_raw):]


def main(atlas="cc400", strategy="nofilt_noglobal", n_jobs=-1):
    config.setup_determinism()
    sub, suffix = _ROIS[atlas]
    tag = f"{atlas}_{strategy}"
    rois_dir = str(config.DATA_ROOT / "ABIDE_I" / "cpac" / strategy / sub)
    pheno = str(config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv")
    device = "cuda"

    print(f"[1/3] {tag}: FC ...")
    data = load_roiseries(rois_dir, pheno, suffix, fd_thresh=config.FD_THRESH)
    ext = FeatureExtractionTools(data_dir="-", cache_dir=str(config.OUTPUTS / "cache"), n_jobs=n_jobs)
    FC = ext.extract_families(data["ts"], tag=tag)["FC"]
    y, sites = np.asarray(data["y"]), np.asarray(data["sites"])
    print(f"      FC {FC.shape}")

    print(f"[2/3] LOSO × {REPS} (logreg) ...")
    probs = {r: np.zeros(len(y)) for r in REPS}
    harm_feats = {r: np.zeros_like(FC) if r in ("raw", "combat") else None for r in REPS}
    ae_latent = {r: [] for r in ("ae", "sae")}
    for r in REPS:
        for test_site, train_sites in loso_splits(sorted(set(sites))):
            tr = np.isin(sites, list(train_sites)); te = sites == test_site
            Xtr, Xte = _rep_features(r, FC[tr], FC[te], sites[tr], sites[te], device)
            sc = StandardScaler().fit(Xtr)
            clf = _clf().fit(sc.transform(Xtr), y[tr])
            probs[r][te] = clf.predict_proba(sc.transform(Xte))[:, 1]
            if harm_feats[r] is not None:
                harm_feats[r][te] = Xte
        print(f"  {r} ok", flush=True)

    print("\n[3/3] resultados (decomposição discriminação × calibração):\n")
    pt = ProfileTools(seed=config.SEED)
    print(f"  {'rep':8} {'AUC':>7} {'ACC':>7} {'site-AUC':>9}  {'ΔAUC':>7} {'ΔACC':>7} {'DeLong p':>9}")
    base_auc = roc_auc_score(y, probs["raw"]); base_acc = accuracy_score(y, (probs["raw"] > 0.5))
    rows = []
    for r in REPS:
        auc = roc_auc_score(y, probs[r]); acc = accuracy_score(y, (probs[r] > 0.5).astype(int))
        site = pt.site_auc(harm_feats[r], sites) if harm_feats[r] is not None else float("nan")
        if r == "raw":
            print(f"  {r:8} {auc:7.3f} {acc:7.3f} {site:9.3f}  {'—':>7} {'—':>7} {'—':>9}")
        else:
            _, _, _, p = delong_roc_test(y, probs["raw"], probs[r])
            print(f"  {r:8} {auc:7.3f} {acc:7.3f} {site:9.3f}  {auc-base_auc:+7.3f} "
                  f"{acc-base_acc:+7.3f} {p:9.4f}")
        rows.append((r, auc, acc, site))

    out = config.OUTPUTS / "harmon_ae"; out.mkdir(parents=True, exist_ok=True)
    import pandas as pd
    pd.DataFrame(rows, columns=["rep", "auc", "acc", "site_auc"]).to_csv(out / f"harmon_ae_{tag}.csv", index=False)
    print(f"\nsalvo em {out}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", choices=list(_ROIS), default="cc400")
    ap.add_argument("--strategy", default="nofilt_noglobal")
    ap.add_argument("--n-jobs", type=int, default=-1)
    a = ap.parse_args()
    main(atlas=a.atlas, strategy=a.strategy, n_jobs=a.n_jobs)
