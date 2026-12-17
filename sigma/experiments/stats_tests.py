"""Testes estatísticos formais p/ o paper (bloqueador do review): significância do delta do ComBat e do 2×2.

1. ComBat delta (edge+ComBat vs edge-none, MESMOS sujeitos): DeLong pareado + bootstrap pareado do ΔAUC.
   Fonte: outputs/edge_combat_preds_<atlas>_<strat>.csv (label, p_none, p_combat) — gerado por run_edge_combat.
2. Efeito de PROTOCOLO (2×2): AUCs por-site LOSO vs AUCs por-rep random-split (edge+ComBat) — Mann-Whitney U.
   Fontes: outputs/edge_combat_<atlas>_<strat>.json (fold_aucs, leakfree) + edge_combat_random_aucs_*.csv.

  python -m sigma.experiments.stats_tests --atlas cc200
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from sigma import config

from tools.stats import delong_roc_test


def _boot_delta(y, pa, pb, n=5000, seed=0):
    """Bootstrap pareado do ΔAUC = AUC(pb) − AUC(pa) reamostrando SUJEITOS. Retorna (delta, lo, hi)."""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    deltas = []
    for _ in range(n):
        b = rng.choice(idx, size=len(idx), replace=True)
        yb = y[b]
        if len(set(yb.tolist())) < 2:
            continue
        deltas.append(roc_auc_score(yb, pb[b]) - roc_auc_score(yb, pa[b]))
    d = np.array(deltas)
    return float(roc_auc_score(y, pb) - roc_auc_score(y, pa)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def main(atlas="cc200", strategy="filt_global"):
    O = config.OUTPUTS
    print(f"=== TESTES ESTATÍSTICOS ({atlas}/{strategy}) ===\n")

    # 1. ComBat delta (pareado, subject-level)
    fp = O / f"edge_combat_preds_{atlas}_{strategy}.csv"
    if fp.exists():
        df = pd.read_csv(fp)
        y, pn, pc = df["label"].values, df["p_none"].values, df["p_combat"].values
        auc_a, auc_b, z, p = delong_roc_test(y, pn, pc)
        d, lo, hi = _boot_delta(y, pn, pc)
        print("[1] ComBat delta (edge+ComBat − edge, MESMOS sujeitos, pooled):")
        print(f"    AUC none={auc_a:.3f} · ComBat={auc_b:.3f} · ΔAUC={d:+.3f}")
        print(f"    DeLong pareado: z={z:.2f}, p={p:.3f}  → {'SIGNIFICATIVO' if p < 0.05 else 'NÃO significativo'}")
        print(f"    Bootstrap pareado 95% CI do ΔAUC: [{lo:+.3f}, {hi:+.3f}]  → "
              f"{'exclui 0' if lo > 0 or hi < 0 else 'CRUZA 0 (não-sig)'}\n")
    else:
        print(f"[1] FALTA {fp.name} — rodar run_edge_combat (salva preds).\n")

    # 2. Efeito de PROTOCOLO (2×2), edge+ComBat: PRIMÁRIO = Wilcoxon PAREADO POR SITE (LOSO vs random, mesmo site)
    lf = O / f"edge_combat_loso_aucs_{atlas}_{strategy}.csv"
    ps = O / f"edge_combat_random_persite_{atlas}_{strategy}.csv"
    rf = O / f"edge_combat_random_aucs_{atlas}_{strategy}.csv"
    if lf.exists() and ps.exists():
        from scipy.stats import wilcoxon
        m = pd.read_csv(lf)[["site", "leakfree"]].rename(columns={"leakfree": "loso"}).merge(
            pd.read_csv(ps).rename(columns={"leakfree": "random"}), on="site").dropna()
        d = m["random"].values - m["loso"].values
        print("[2] Efeito de PROTOCOLO (edge+ComBat) — PRIMÁRIO: Wilcoxon PAREADO POR SITE (random − LOSO):")
        print(f"    n_sites pareados={len(m)} · LOSO média={m['loso'].mean():.3f} · random média={m['random'].mean():.3f} · Δ médio={d.mean():+.3f}")
        print(f"    {int((d > 0).sum())}/{len(d)} sites inflam sob random-split")
        if len(d) >= 6:
            w, p = wilcoxon(m["random"].values, m["loso"].values, alternative="greater")
            print(f"    Wilcoxon pareado (random>LOSO): W={w:.0f}, p={p:.3f}  → "
                  f"{'SIGNIFICATIVO' if p < 0.05 else 'NÃO significativo'}")
        if rf.exists():                            # sensitivity: Mann-Whitney (não-pareado)
            from scipy.stats import mannwhitneyu
            rnd = pd.read_csv(rf)["leakfree"].dropna().values
            u, pu = mannwhitneyu(rnd, m["loso"].values, alternative="greater")
            print(f"    [sensitivity] Mann-Whitney não-pareado: U={u:.0f}, p={pu:.3f}\n")
    else:
        miss = [f.name for f in (lf, ps) if not f.exists()]
        print(f"[2] FALTA {miss} — rodar run_edge_combat (--seeds 42) e run_edge_combat_random (per-site).\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", default="cc200")
    ap.add_argument("--strategy", default="filt_global")
    main(**vars(ap.parse_args()))
