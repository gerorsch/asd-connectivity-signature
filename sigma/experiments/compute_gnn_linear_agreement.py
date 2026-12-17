"""Gera o artefato que FALTAVA: métricas de concordância GNN-vs-linear (r, concordância de sinal,
sobreposição de significância) — antes só hardcoded na fig_D. Coleta também o AUC LOSO da GNN gated.

Saída: sigma/outputs/gnn_linear_agreement.json.
Rodar: python -m sigma.experiments.compute_gnn_linear_agreement
"""
from __future__ import annotations

import json

import numpy as np

from sigma import config

GNN = config.OUTPUTS / "confirm_structure_cc200_filt_global.json"
LIN = config.OUTPUTS / "dmn_linear_confirm_cc200_filt_global.json"
LIN_M = config.OUTPUTS / "dmn_linear_confirm_cc200_filt_global_motionrm.json"
GNN_AUC = config.OUTPUTS / "braingnn_dyn_cc200_filt_global_gated_l10.001_loso.json"
OUT = config.OUTPUTS / "gnn_linear_agreement.json"


def main():
    gnn = json.loads(GNN.read_text())
    lin = json.loads(LIN.read_text())
    linm = json.loads(LIN_M.read_text())

    # alinhar os 36 pares por nome
    gp = {(r["net_a"], r["net_b"]): r for r in gnn["pairs"]}
    lp = {(r["net_a"], r["net_b"]): r for r in lin["pairs"]}
    keys = [k for k in gp if k in lp]
    gv = np.array([gp[k]["asd_minus_td"] for k in keys])
    lv = np.array([lp[k]["asd_minus_td_Z"] for k in keys])

    r_lin = float(np.corrcoef(gv, lv)[0, 1])
    sign_agree = np.sign(gv) == np.sign(lv)
    gnn_sig = {k for k in keys if gp[k]["sig"]}
    lin_sig = {k for k in keys if lp[k]["sig"]}
    both = gnn_sig & lin_sig

    auc = json.loads(GNN_AUC.read_text())
    gnn_auc_pooled = auc.get("pooled_auc_mean")
    gnn_auc_meanfold = auc.get("mean_fold_auc_mean")

    out = dict(
        n_pairs=len(keys),
        r_with_linear=round(r_lin, 6),
        sign_concordance_count=int(sign_agree.sum()),
        sign_concordance_fraction=round(float(sign_agree.mean()), 6),
        gnn_n_sig=len(gnn_sig),
        linear_n_sig_baseline=len(lin_sig),
        linear_n_sig_motion=sum(r["sig"] for r in linm["pairs"]),
        both_sig=len(both),
        gnn_only_sig=len(gnn_sig - lin_sig),
        gnn_recovers_dmn=bool(("Default(DMN)", "Default(DMN)") in gnn_sig),
        # estabilidade entre seeds (do confirm_structure)
        n_seeds=len(gnn["seeds"]),
        split_half_r_fixed=round(float(gnn["seed_split_half_r"]), 6),
        split_half_median=round(float(gnn["seed_split_half_median"]), 6),
        split_half_ci95=[round(float(x), 6) for x in gnn["seed_split_half_ci95"]],
        # AUC LOSO
        gnn_auc_pooled=round(float(gnn_auc_pooled), 6) if gnn_auc_pooled is not None else None,
        gnn_auc_meanfold=round(float(gnn_auc_meanfold), 6) if gnn_auc_meanfold is not None else None,
        sources=dict(gnn="confirm_structure_cc200_filt_global.json",
                     linear="dmn_linear_confirm_cc200_filt_global.json",
                     gnn_auc="braingnn_dyn_cc200_filt_global_gated_l10.001_loso.json"),
    )
    OUT.write_text(json.dumps(out, indent=2))
    print(f"[gnn-agree] r_lin={out['r_with_linear']:.3f} · sign={out['sign_concordance_count']}/"
          f"{out['n_pairs']} ({out['sign_concordance_fraction']*100:.0f}%) · gnn_sig={out['gnn_n_sig']} "
          f"· lin_sig={out['linear_n_sig_baseline']}({out['linear_n_sig_motion']} motion) · "
          f"both={out['both_sig']} · gnn_auc~{out['gnn_auc_meanfold']:.3f} → {OUT}", flush=True)
    return out


if __name__ == "__main__":
    main()
