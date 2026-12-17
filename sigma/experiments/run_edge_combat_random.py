"""Nosso modelo EDGE-NATIVO + ComBat sob o PROTOCOLO DELES (random-split), p/ o quadro 2×2 protocolo×modelo.

Espelha run_edge_combat (LOSO) mas troca o split: StratifiedShuffleSplit estratificado por SITE (site VAZA em
treino E teste, como o RethinkingBCA), n_rep repetições, test_size=0.2. Métrica deles = média do AUC de teste
sobre repetições. Reusa _train_fold/_extract/_clf_auc (auditados) e harmonize_loso.

  python -m sigma.experiments.run_edge_combat_random --atlas cc200 --n-rep 10
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit

from sigma import config
from sigma.eval.loso import stratified_val_indices
from sigma.experiments.braingnn_data import build_connectomes
from sigma.experiments.roiseries import load_roiseries
from sigma.experiments.run_edgenet import _candidate_edges, _prep_ts, _train_fold
from sigma.experiments.run_edge_combat import _clf_auc, _extract

from tools.harmonization import harmonize_loso

_ROIS = {"cc200": ("rois_cc200", "_rois_cc200.1D"), "cc400": ("rois_cc400", "_rois_cc400.1D")}


def run(atlas="cc200", strategy="filt_global", M=2000, L=116, n_rep=10, epochs=80, lr=1e-3,
        patience=12, device=None):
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
    conds = ["none", "leakfree"]
    print(f"[setup] {atlas}: {len(y)} suj · protocolo DELES (StratShuffle estratif por SITE) · "
          f"n_rep={n_rep} test=0.2", flush=True)

    # StratifiedShuffleSplit estratificado por SITE = protocolo do RethinkingBCA (site vaza)
    sss = StratifiedShuffleSplit(n_splits=n_rep, test_size=0.2, random_state=0)
    rep_auc = {c: [] for c in conds}
    rand_rec = {"site": [], "label": [], "prob": []}      # predições de teste por site (todos os reps)
    for rep, (pool, te) in enumerate(sss.split(np.zeros(len(y)), sites)):
        config.setup_determinism(rep)
        tr_rel, va_rel = stratified_val_indices(y[pool], 0.1, rep)
        tr, va = pool[tr_rel], pool[va_rel]
        src, dst = _candidate_edges(fc, pool, M)
        _, _, _, _, model = _train_fold(TS, fc, y, sex, tr, va, te, N, src, dst, rep, device,
                                        epochs, lr, patience, mp_layers=0, lam_sparse=1e-3, readout="edge")
        Htr, Hte = _extract(model, TS, pool, device), _extract(model, TS, te, device)
        line = f"  rep{rep}"
        for c in conds:
            Hh_tr, Hh_te = harmonize_loso(Htr, sites[pool], Hte, sites[te], mode=c,
                                          covars_train=sex[pool][:, None], covars_test=sex[te][:, None])
            p, au = _clf_auc(Hh_tr, y[pool], sex[pool], Hh_te, y[te], sex[te])
            rep_auc[c].append(au); line += f"  {c}={au:.3f}"
            if c == "leakfree":                    # acumula predições de teste POR SITE (p/ teste pareado por-site)
                rand_rec["site"].extend(sites[te].tolist())
                rand_rec["label"].extend(y[te].tolist()); rand_rec["prob"].extend(p.tolist())
        print(line, flush=True)

    import pandas as pd                             # salva AUCs por-rep p/ o teste de protocolo (2×2)
    pd.DataFrame({c: rep_auc[c] for c in conds}).to_csv(
        config.OUTPUTS / f"edge_combat_random_aucs_{atlas}_{strategy}.csv", index=False)
    # AUC POR-SITE sob random-split (pool das aparições de teste de cada site) — p/ Wilcoxon pareado por site
    rr = pd.DataFrame(rand_rec)
    rows = []
    for s, g in rr.groupby("site"):
        if g["label"].nunique() > 1:
            rows.append((s, roc_auc_score(g["label"].values, g["prob"].values)))
    pd.DataFrame(rows, columns=["site", "leakfree"]).to_csv(
        config.OUTPUTS / f"edge_combat_random_persite_{atlas}_{strategy}.csv", index=False)
    print(f"\n=== edge-nativo + ComBat sob PROTOCOLO DELES (random-split) · {atlas} ===")
    print(f"{'condição':<20} {'AUC (média reps)':>18}")
    print("-" * 40)
    for c in conds:
        a = np.array(rep_auc[c])
        tag = "edge (sem ComBat)" if c == "none" else "edge + ComBat"
        print(f"{tag:<20} {a.mean():>10.3f} ±{a.std():.3f}", flush=True)
    print(f"\nRef: Han dual-pathway random-split (paper) 0.732 · NOSSO edge+ComBat LOSO 0.700/mean-fold 0.681")
    print(f"     → compara MODELO no MESMO protocolo (deles).", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", choices=list(_ROIS), default="cc200")
    ap.add_argument("--strategy", default="filt_global")
    ap.add_argument("--M", type=int, default=2000)
    ap.add_argument("--L", type=int, default=116)
    ap.add_argument("--n-rep", dest="n_rep", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=12)
    t0 = time.time()
    run(**vars(ap.parse_args()))
    print(f"\n[done] {time.time() - t0:.0f}s", flush=True)
