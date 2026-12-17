"""ComBat no EMBEDDING de aresta do EdgeTemporalNet corrigido — ataca a CALIBRAÇÃO cross-site (pooled≪mean-fold).

Hipótese (do George): o edge model corrigido discrimina within-site (~0.65 mean-fold) mas os escores não são
comparáveis entre sites (pooled ~0.62). ComBat leakage-free no embedding H (por-aresta) alinha location/scale
entre sites → fecha o gap pooled↔mean-fold e sobe acurácia (padrão já visto no braingnn_demo).

Por fold LOSO (leakage-free ponta-a-ponta):
  1. treina EdgeTemporalNet(readout='edge') no treino (_train_fold auditado) → modelo best.
  2. extrai H (M-dim) de treino e teste via model.embed (fonte única = readout do forward).
  3. condições: none vs ComBat leakfree (covar=SEXO — conhecido no teste, sem leakage; dx/idade NÃO).
     harmonize_loso: fit no treino; teste harmonizado das próprias features.
  4. classificador honesto sobre o embedding: StandardScaler(fit treino)+logreg, features=[H | sexo].
  5. métricas: pooled/mean-fold/acc por condição + site_effect_score(H) antes/depois.

  python -m sigma.experiments.run_edge_combat --atlas cc200 --seeds 42            # 1 seed (verificar 1º)
  python -m sigma.experiments.run_edge_combat --atlas cc200 --smoke 3             # smoke 3 folds
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from sigma import config
from sigma.eval.loso import assert_no_site_leakage, loso_splits, stratified_val_indices
from sigma.experiments.braingnn_data import build_connectomes
from sigma.experiments.roiseries import load_roiseries
from sigma.experiments.run_edgenet import _candidate_edges, _prep_ts, _train_fold

from tools.harmonization import harmonize_loso, site_effect_score

_ROIS = {"cc200": ("rois_cc200", "_rois_cc200.1D"), "cc400": ("rois_cc400", "_rois_cc400.1D")}


@torch.no_grad()
def _extract(model, TS, idx, device, bs=16):
    """Embedding H (n, M) dos sujeitos `idx`, em chunks (o coflut é grande). Usa model.embed (fonte única)."""
    model.eval(); out = []
    for s in range(0, len(idx), bs):
        b = idx[s:s + bs]
        out.append(model.embed(torch.from_numpy(TS[b]).to(device)).cpu().numpy())
    return np.concatenate(out, 0)


def _clf_auc(Htr, ytr, sxtr, Hte, yte, sxte, C=0.01):
    """StandardScaler(fit treino)+logreg sobre [H | sexo]. Retorna (probs_teste, auc_fold_ou_None)."""
    sc = StandardScaler().fit(Htr)
    Xtr = np.hstack([sc.transform(Htr), sxtr[:, None]])
    Xte = np.hstack([sc.transform(Hte), sxte[:, None]])
    clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(Xtr, ytr)
    p = clf.predict_proba(Xte)[:, 1]
    au = roc_auc_score(yte, p) if len(set(yte.tolist())) > 1 else None
    return p, au


def run(atlas="cc200", strategy="filt_global", M=2000, L=116, seeds=None, smoke=0,
        epochs=80, lr=1e-3, patience=12, device=None):
    seeds = seeds or [42]
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    sub, suffix = _ROIS[atlas]
    data = load_roiseries(str(config.DATA_ROOT / "ABIDE_I" / "cpac" / strategy / sub),
                          str(config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv"),
                          suffix, fd_thresh=config.FD_THRESH)
    y, sites = data["y"], data["sites"]
    sex = (data["sex"] == 2).astype(np.float32)
    fc, _ = build_connectomes(data["ts"], tag=f"{atlas}_{strategy}")
    N = fc.shape[1]
    TS = _prep_ts(data["ts"], L=L)
    splits = loso_splits(sorted(set(sites)))
    if smoke:
        splits = splits[:smoke]
    conds = ["none", "leakfree"]
    print(f"[setup] {atlas}/{strategy}: {len(y)} suj · N={N} M={M} L={L} · {len(splits)} folds · seeds={seeds}",
          flush=True)

    per_seed = {c: [] for c in conds}
    site_before, site_after = [], []
    for seed in seeds:
        config.setup_determinism(seed)
        # modelo-cabeça (âncora de sanidade) + logreg por condição
        head_p, head_y = [], []
        cond_p = {c: [] for c in conds}; cond_y = {c: [] for c in conds}; cond_fold = {c: [] for c in conds}
        loso_sites = []                          # site de cada fold-AUC (p/ o teste pareado por-site)
        for test_site, train_sites in splits:
            assert_no_site_leakage(train_sites, test_site)
            pool = np.where(np.isin(sites, list(train_sites)))[0]
            te = np.where(sites == test_site)[0]
            tr_rel, va_rel = stratified_val_indices(y[pool], 0.1, seed)
            tr, va = pool[tr_rel], pool[va_rel]
            src, dst = _candidate_edges(fc, pool, M)
            au, tp, ty, bv, model = _train_fold(TS, fc, y, sex, tr, va, te, N, src, dst, seed, device,
                                                epochs, lr, patience, mp_layers=0, lam_sparse=1e-3,
                                                readout="edge")
            head_p.extend(tp.tolist()); head_y.extend(ty.tolist())
            # embeddings (treino = pool inteiro p/ o classificador; teste = te)
            Htr = _extract(model, TS, pool, device)
            Hte = _extract(model, TS, te, device)
            if seed == seeds[0]:
                site_before.append(site_effect_score(Htr, sites[pool], seed))
            for c in conds:
                Hh_tr, Hh_te = harmonize_loso(Htr, sites[pool], Hte, sites[te], mode=c,
                                              covars_train=sex[pool][:, None], covars_test=sex[te][:, None])
                if c == "leakfree" and seed == seeds[0]:
                    site_after.append(site_effect_score(Hh_tr, sites[pool], seed))
                p, fau = _clf_auc(Hh_tr, y[pool], sex[pool], Hh_te, y[te], sex[te])
                cond_p[c].extend(p.tolist()); cond_y[c].extend(y[te].tolist())
                if fau is not None:
                    cond_fold[c].append(fau)
                    if c == "leakfree":
                        loso_sites.append(test_site)   # site alinhado c/ cond_fold["leakfree"]
            print(f"  seed={seed} site={test_site:<12} n={len(te):3d} head-AUC={au:.3f}", flush=True)
        for c in conds:
            yy, pp = np.array(cond_y[c]), np.array(cond_p[c])
            per_seed[c].append(dict(pooled=roc_auc_score(yy, pp), mean_fold=float(np.mean(cond_fold[c])),
                                    acc=accuracy_score(yy, (pp >= 0.5).astype(int)),
                                    fold_aucs=[float(x) for x in cond_fold[c]]))   # p/ teste de protocolo (2×2)
        if seed == seeds[0]:                    # salva predições PAREADAS + AUCs por-site p/ os testes formais
            import pandas as pd
            pd.DataFrame({"label": cond_y["none"], "p_none": cond_p["none"],
                         "p_combat": cond_p["leakfree"]}).to_csv(
                config.OUTPUTS / f"edge_combat_preds_{atlas}_{strategy}.csv", index=False)
            pd.DataFrame({"site": loso_sites, "none": cond_fold["none"], "leakfree": cond_fold["leakfree"]}).to_csv(
                config.OUTPUTS / f"edge_combat_loso_aucs_{atlas}_{strategy}.csv", index=False)
        hp, hy = np.array(head_p), np.array(head_y)
        print(f"[seed {seed}] head(model) pooled={roc_auc_score(hy, hp):.3f}", flush=True)

    print(f"\n=== ComBat no embedding de aresta · {atlas} LOSO ===")
    print(f"{'condição':<12} {'pooled':>8} {'mean-fold':>10} {'acc':>7}   (linear FC: 0.724/0.709)")
    print("-" * 52)
    for c in conds:
        pl = np.array([s["pooled"] for s in per_seed[c]]); mf = np.array([s["mean_fold"] for s in per_seed[c]])
        ac = np.array([s["acc"] for s in per_seed[c]])
        tag = "none (cru)" if c == "none" else "ComBat leakfree"
        print(f"{tag:<12} {pl.mean():>8.3f} {mf.mean():>10.3f} {ac.mean():>7.3f}"
              + (f"  ±{pl.std():.3f}" if len(seeds) > 1 else ""), flush=True)
    if site_before:
        print(f"\nsite_effect_score(H): antes={np.mean(site_before):.3f} → depois(ComBat)={np.mean(site_after):.3f}"
              f"  (chance≈{1/len(set(sites)):.3f})", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", choices=list(_ROIS), default="cc200")
    ap.add_argument("--strategy", default="filt_global")
    ap.add_argument("--M", type=int, default=2000)
    ap.add_argument("--L", type=int, default=116)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--smoke", type=int, default=0, help="rodar só os N primeiros folds (verificação)")
    t0 = time.time()
    run(**vars(ap.parse_args()))
    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)
