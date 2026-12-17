"""Fecha o 2×2 da replicação do dual-pathway: tabela + testes pareados.

Lê os JSONs de run_dual_pathway.py (protocolos `stratified` e `loso`) e responde às duas
perguntas que o desenho foi feito para responder:

  Q1 (validação do porte): sob o split DELES, o nosso port reproduz o achado do paper
      (dual ≈ linear, sem ganho)? Referência: dual 0.732 · melhor baseline 0.737.
  Q2 (o resultado novo): sob LOSO, o RANKING muda? A alegação do Han é relativa
      ("GDL não ajuda"), então o que interessa não é a queda absoluta de AUC — é se a
      conclusão dual-vs-linear se inverte, se mantém, ou se amplifica.

Teste: Wilcoxon pareado dual-vs-linear DENTRO de cada protocolo (pares = repetições no
stratified, = sites no LOSO). Pareado porque os dois modelos veem exatamente o mesmo split.
Também reporta a queda de cada modelo entre protocolos (não-pareada: repetições e sites não
se correspondem) — essa é descritiva, não inferencial.

Rodar: python -m sigma.experiments.analyze_dual_pathway
"""
from __future__ import annotations

import json

import numpy as np
from scipy import stats

from sigma import config

PAPER = {"dual": 0.732, "linear": 0.737}   # Han et al. 2026, npj AI 2:19, ABIDE


def _load(protocol, atlas="cc200", strategy="filt_global"):
    p = config.OUTPUTS / f"dual_pathway_{protocol}_{atlas}_{strategy}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def _paired(d, l, label):
    d, l = np.asarray(d, float), np.asarray(l, float)
    m = ~(np.isnan(d) | np.isnan(l))
    d, l = d[m], l[m]
    if len(d) < 3 or np.allclose(d, l):
        return dict(n=int(len(d)), delta=float(np.mean(d - l)), p=1.0, wins=0)
    w = stats.wilcoxon(d, l, zero_method="zsplit")
    return dict(n=int(len(d)), delta=float(np.mean(d - l)), p=float(w.pvalue),
                wins=int((d > l).sum()), label=label)


def main(atlas="cc200", strategy="filt_global"):
    st, lo = _load("stratified", atlas, strategy), _load("loso", atlas, strategy)

    print("=== 2×2: dual-pathway (Han et al. 2026) × protocolo, coorte ABIDE I N=884 ===\n")
    print(f"{'':<22}{'dual-pathway':>16}{'linear (logreg)':>18}{'Δ (dual−lin)':>15}")
    rows = {}
    for name, r in (("split deles (site)", st), ("LOSO (site inédito)", lo)):
        if r is None:
            print(f"{name:<22}{'— não rodado —':>16}")
            continue
        d = np.array([f["dual_auc"] for f in r["folds"]], float)
        l = np.array([f["linear_auc"] for f in r["folds"]], float)
        rows[name] = (d, l)
        print(f"{name:<22}{np.nanmean(d):>9.3f} ±{np.nanstd(d):<5.3f}"
              f"{np.nanmean(l):>11.3f} ±{np.nanstd(l):<5.3f}"
              f"{np.nanmean(d)-np.nanmean(l):>+15.3f}")
    print(f"{'paper (referência)':<22}{PAPER['dual']:>9.3f}{'':<6}{PAPER['linear']:>11.3f}"
          f"{'':<6}{PAPER['dual']-PAPER['linear']:>+15.3f}")

    print("\n=== Q1/Q2 — Wilcoxon pareado dual vs linear, dentro de cada protocolo ===")
    print(f"{'protocolo':<22}{'Δ médio':>10}{'p':>10}{'folds dual↑':>14}")
    for name, (d, l) in rows.items():
        t = _paired(d, l, name)
        print(f"{name:<22}{t['delta']:>+10.4f}{t['p']:>10.4f}{t['wins']:>7}/{t['n']}")

    if len(rows) == 2:
        (ds, ls), (dl, ll) = rows["split deles (site)"], rows["LOSO (site inédito)"]
        print("\n=== queda entre protocolos (descritiva — repetições e sites não se pareiam) ===")
        print(f"  dual-pathway : {np.nanmean(ds):.3f} → {np.nanmean(dl):.3f}"
              f"  ({np.nanmean(dl)-np.nanmean(ds):+.3f})")
        print(f"  linear       : {np.nanmean(ls):.3f} → {np.nanmean(ll):.3f}"
              f"  ({np.nanmean(ll)-np.nanmean(ls):+.3f})")
        gap_s, gap_l = np.nanmean(ds - ls), np.nanmean(dl - ll)
        print(f"  gap dual−linear: {gap_s:+.3f} → {gap_l:+.3f}  ({gap_l-gap_s:+.3f})")
        print("\nLEITURA: a alegação do Han é RELATIVA. Se o gap continuar ≈0 sob LOSO, a "
              "conclusão dele SOBREVIVE ao protocolo honesto (e nós a fortalecemos). Se o gap "
              "ficar mais NEGATIVO, o GDL é ainda pior sob shift de site. Se ficar POSITIVO, "
              "há um achado grande — e aí é obrigatório checar variância entre sites antes de "
              "acreditar.")

    if lo is not None:
        print("\n=== LOSO por site (dual − linear) ===")
        f = sorted(lo["folds"], key=lambda x: (x["dual_auc"] - x["linear_auc"]))
        for r in f:
            print(f"  {r['site']:<18} n={r['n_test']:<4} dual={r['dual_auc']:.3f} "
                  f"lin={r['linear_auc']:.3f}  Δ={r['dual_auc']-r['linear_auc']:+.3f}")
        if "linear_pooled" in lo:
            print(f"\n  linear pooled LOSO = {lo['linear_pooled']:.3f} "
                  f"(âncora do catálogo: 0.724 cc200)")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", default="cc200")
    ap.add_argument("--strategy", default="filt_global")
    main(**vars(ap.parse_args()))
