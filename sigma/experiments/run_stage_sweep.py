"""Driver dos Stages — roda base/film/adv/full em sequência e tabula os deltas sobre o piso.

Espera (opcional) o piso terminar, depois roda cada stage × multi-seed e imprime uma tabela final
comparando pooled AUC, mean-fold AUC, ACC. Salva tudo em outputs/stage_sweep_<atlas>.json.
"""
from __future__ import annotations

import argparse
import json
import time

from sigma import config
from sigma.experiments import run_braingnn_plus

STAGES = ["base", "film", "adv", "full"]


def main(atlas="cc200", strategy="filt_global", epochs=100, lr=1e-2, patience=12, k=20, seeds=None):
    results = {}
    for stage in STAGES:
        print(f"\n######## STAGE = {stage} ########", flush=True)
        results[stage] = run_braingnn_plus.run(atlas=atlas, strategy=strategy, stage=stage,
                                               epochs=epochs, lr=lr, patience=patience, k=k,
                                               seeds=seeds)
    # tabela final
    print("\n\n================ STAGE SWEEP — RESUMO ================", flush=True)
    print(f"{'stage':<6} {'pooled AUC':>16} {'mean-fold AUC':>16} {'accuracy':>14}")
    for s in STAGES:
        r = results[s]
        print(f"{s:<6} {r['pooled_auc_mean']:.3f}±{r['pooled_auc_std']:.3f}    "
              f"{r['mean_fold_auc_mean']:.3f}±{r['mean_fold_auc_std']:.3f}    "
              f"{r['acc_mean']:.3f}±{r['acc_std']:.3f}", flush=True)
    out = config.OUTPUTS / f"stage_sweep_{atlas}_{strategy}.json"
    out.write_text(json.dumps({s: results[s] for s in STAGES}, indent=2))
    print(f"\n[saved] {out}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", default="cc200")
    ap.add_argument("--strategy", default="filt_global")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    t0 = time.time()
    main(**{k: v for k, v in vars(ap.parse_args()).items()})
    print(f"[ALL DONE] {time.time() - t0:.0f}s", flush=True)
