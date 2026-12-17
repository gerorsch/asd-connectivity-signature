"""Sadeghi FIEL sob LOSO: tsfresh node features → seleção XGBoost (importância≥thr, SÓ no treino) → classifica.

Por fold (leakage-free): XGBoost fit no treino → mantém features com importância ≥ thr → refit XGBoost + logreg
nas selecionadas → prevê teste. Reporta pooled/mean-fold AUC (XGBoost e logreg), nº médio de features
selecionadas, e site-AUC das selecionadas (monitor de viés — DADO, não veredito).

  python -m sigma.experiments.run_tsfresh_xgb --atlas cc200 --seeds 42
"""
from __future__ import annotations

import argparse
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from sigma import config
from sigma.eval.loso import loso_splits
from sigma.experiments.roiseries import load_roiseries  # noqa: F401 (mantém API consistente)

from tools.harmonization import site_effect_score

_XGB = dict(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.3, reg_lambda=1.0, tree_method="hist", eval_metric="logloss")


def _xgb(seed, spw):
    return XGBClassifier(random_state=seed, scale_pos_weight=spw, n_jobs=8, **_XGB)


def run(atlas="cc200", strategy="filt_global", L=116, seeds=None, thr=0.01, topk_min=20):
    seeds = seeds or config.SEEDS
    cache = config.OUTPUTS / "cache" / f"tsfresh_{atlas}_{strategy}_L{L}.npz"
    if not cache.exists():
        print(f"FALTA {cache.name} — rodar tsfresh_extract primeiro."); return
    z = np.load(cache, allow_pickle=True)
    X, y, sites = z["X"], z["y"], z["sites"]
    splits = loso_splits(sorted(set(sites.tolist())))
    print(f"[setup] {atlas}: {X.shape[0]} suj · {X.shape[1]} features tsfresh · thr={thr} · {len(seeds)} seeds\n",
          flush=True)

    res = {"xgb": [], "logreg": [], "nsel": [], "siteauc": []}
    for seed in seeds:
        px, pl, yy, nsel, sa = [], [], [], [], []
        for test_site, train_sites in splits:
            tr = np.where(np.isin(sites, list(train_sites)))[0]
            te = np.where(sites == test_site)[0]
            spw = float((y[tr] == 0).sum()) / max(1, (y[tr] == 1).sum())
            sel_model = _xgb(seed, spw).fit(X[tr], y[tr])          # SELEÇÃO: importâncias no TREINO
            imp = sel_model.feature_importances_
            keep = np.where(imp >= thr)[0]
            if len(keep) < topk_min:                              # fallback: top-K se ≥thr der poucas
                keep = np.argsort(-imp)[:topk_min]
            nsel.append(len(keep))
            Xtr, Xte = X[tr][:, keep], X[te][:, keep]
            # classificador XGBoost nas selecionadas
            px.extend(_xgb(seed, spw).fit(Xtr, y[tr]).predict_proba(Xte)[:, 1].tolist())
            # classificador logreg nas selecionadas (control)
            sc = StandardScaler().fit(Xtr)
            lg = LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced").fit(sc.transform(Xtr), y[tr])
            pl.extend(lg.predict_proba(sc.transform(Xte))[:, 1].tolist())
            yy.extend(y[te].tolist())
            sa.append(site_effect_score(Xtr, sites[tr]))          # site-AUC das selecionadas (treino)
        yy = np.array(yy)
        res["xgb"].append(roc_auc_score(yy, np.array(px)))
        res["logreg"].append(roc_auc_score(yy, np.array(pl)))
        res["nsel"].append(np.mean(nsel)); res["siteauc"].append(np.mean(sa))
        print(f"  seed={seed}  XGB={res['xgb'][-1]:.3f}  logreg-sel={res['logreg'][-1]:.3f}  "
              f"nsel≈{np.mean(nsel):.0f}  site-acc={np.mean(sa):.2f}", flush=True)

    print(f"\n=== tsfresh + seleção XGBoost (Sadeghi fiel) · {atlas} LOSO ===")
    for k, tag in [("xgb", "tsfresh+XGBoost"), ("logreg", "tsfresh+logreg")]:
        a = np.array(res[k]); print(f"  {tag:<16} pooled {a.mean():.3f} ± {a.std():.3f}")
    print(f"  features selecionadas ≈ {np.mean(res['nsel']):.0f} · site-acc médio {np.mean(res['siteauc']):.2f} "
          f"(chance {1/len(set(sites.tolist())):.2f})")
    print(f"\nRef: linear FC 0.724 · XGBoost-FC 0.728. CRITÉRIO: > 0.724 = features temporais tsfresh ajudam.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", choices=["cc200", "cc400"], default="cc200")
    ap.add_argument("--strategy", default="filt_global")
    ap.add_argument("--L", type=int, default=116)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--thr", type=float, default=0.01)
    t0 = time.time()
    run(**{k: v for k, v in vars(ap.parse_args()).items()})
    print(f"\n[done] {time.time()-t0:.0f}s", flush=True)
