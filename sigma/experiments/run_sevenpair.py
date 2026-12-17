"""C1.2–C1.5 — Orquestrador da classificação por par de redes (resposta ao parecer: "os 7 pares,
sozinhos, classificam?"). Roda M0–M3 + nulo aleatório, testes DeLong/Nadeau-Bengio, e emite todas as
saídas em outputs/sevenpair/. Idempotente, um único comando, tudo CPU/seed explícita.

  python -m sigma.experiments.run_sevenpair --atlas cc200 [--n-null 200]

GATE (C1.2): M0 deve reproduzir pooled 0.724 ± 0.002. Se não, PARA e reporta.
"""
from __future__ import annotations

import argparse
import csv
import json

import numpy as np

from sigma import config
from sigma.experiments.sevenpair_data import PAIR_NAMES, SevenPairFeatureTools
from sigma.experiments.sevenpair_models import C_FIXED, SevenPairModelTools

OUT = config.OUTPUTS / "sevenpair"
M0_TARGET, M0_TOL = 0.724, 0.002


def _fmt(v):
    return "" if v is None else v


def main(atlas="cc200", strategy="filt_global", n_null=200, k=7):
    OUT.mkdir(parents=True, exist_ok=True)
    feats = SevenPairFeatureTools(atlas, strategy).load()
    X36 = feats.features_36()
    can = feats.canonical7()
    y = feats.y
    mdl = SevenPairModelTools(feats, C=C_FIXED)
    print(f"[C1] N={len(y)} ASD={int(y.sum())} sites={len(set(feats.sites))} · C={C_FIXED} (fixo) · "
          f"7 canônicos={can['names']}", flush=True)

    # ---- M0: reproduzir 0.724 (GATE) --------------------------------------
    print("[M0] baseline completo (19.900 arestas) ...", flush=True)
    m0 = mdl.m0_full()
    print(f"[M0] pooled={m0['pooled']} mean-fold={m0['mean_fold']}±{m0['std_fold']} "
          f"bal-acc={m0['bal_acc']}", flush=True)
    if abs(m0["pooled"] - M0_TARGET) > M0_TOL:
        raise SystemExit(f"GATE FALHOU: M0 pooled={m0['pooled']} != {M0_TARGET}±{M0_TOL}. "
                         "Divergência de folds/pré-processamento — parar e reportar.")
    print(f"[M0] GATE OK (|{m0['pooled']}-{M0_TARGET}| <= {M0_TOL})", flush=True)

    # ---- M1 / M2 / M3 -----------------------------------------------------
    print("[M1] 7 pares fixos ...", flush=True)
    m1 = mdl.m1_seven_fixed(X36)
    print("[M2] 36 pares ...", flush=True)
    m2 = mdl.m2_all36(X36)
    print("[M3] 7 pares re-selecionados por fold (aninhado) ...", flush=True)
    m3 = mdl.m3_seven_nested(X36, k=k)
    for tag, m in [("M1", m1), ("M2", m2), ("M3", m3)]:
        print(f"[{tag}] pooled={m['pooled']} mean-fold={m['mean_fold']}±{m['std_fold']} "
              f"bal-acc={m['bal_acc']}", flush=True)

    # concordância de seleção M3 com os 7 canônicos
    overlaps = [s["n_overlap_canonical"] for s in m3["selections"]]
    full = sum(o == can["n"] for o in overlaps)
    print(f"[M3] os 7 canônicos re-selecionados integralmente em {full}/{len(overlaps)} folds · "
          f"overlap médio {np.mean(overlaps):.1f}/{can['n']}", flush=True)

    # ---- nulo de 7 pares aleatórios ---------------------------------------
    print(f"[null] {n_null} sorteios de {k}/36 pares (seeds 0..{n_null-1}) ...", flush=True)
    null_auc, null_draws = mdl.random_null(X36, n_draws=n_null, k=k, seed_base=0)
    p_emp_m1 = float((1 + (null_auc >= m1["pooled"]).sum()) / (n_null + 1))
    p_emp_m3 = float((1 + (null_auc >= m3["pooled"]).sum()) / (n_null + 1))
    print(f"[null] mediana={np.median(null_auc):.4f} p95={np.percentile(null_auc,95):.4f} "
          f"max={null_auc.max():.4f} · p_emp(M1)={p_emp_m1:.4f} p_emp(M3)={p_emp_m3:.4f}", flush=True)

    # ---- testes estatísticos M1/M3 vs M0 ----------------------------------
    dl_m1 = mdl.delong(y, m1["probs"], m0["probs"])
    dl_m3 = mdl.delong(y, m3["probs"], m0["probs"])
    nb_m1 = mdl.nadeau_bengio(m1["fold_auc"], m0["fold_auc"], m0["n_train"], m0["n_test"])
    nb_m3 = mdl.nadeau_bengio(m3["fold_auc"], m0["fold_auc"], m0["n_train"], m0["n_test"])
    print(f"[DeLong] M1 vs M0: z={dl_m1['z']} p={dl_m1['p']:.4g} · "
          f"M3 vs M0: z={dl_m3['z']} p={dl_m3['p']:.4g}", flush=True)
    print(f"[Nadeau-Bengio] M1 vs M0: p={nb_m1['p']:.4g} · M3 vs M0: p={nb_m3['p']:.4g}", flush=True)

    # ---- serialização -----------------------------------------------------
    def slim(m):
        return {k2: v for k2, v in m.items() if k2 != "probs"}

    models = {"M0": slim(m0), "M1": slim(m1), "M2": slim(m2), "M3": slim(m3)}
    results = dict(
        atlas=atlas, strategy=strategy, C_fixed=C_FIXED, k=k, N=int(len(y)),
        canonical7=can, m0_gate=dict(target=M0_TARGET, tol=M0_TOL, pooled=m0["pooled"], passed=True),
        models=models,
        random_null=dict(n_draws=n_null, k=k, seeds="0..%d" % (n_null - 1),
                         median=round(float(np.median(null_auc)), 4),
                         p95=round(float(np.percentile(null_auc, 95)), 4),
                         mean=round(float(null_auc.mean()), 4),
                         max=round(float(null_auc.max()), 4),
                         p_emp_M1=p_emp_m1, p_emp_M3=p_emp_m3),
        stats=dict(delong_M1_vs_M0=dl_m1, delong_M3_vs_M0=dl_m3,
                   nadeau_bengio_M1_vs_M0=nb_m1, nadeau_bengio_M3_vs_M0=nb_m3),
        m3_fold_overlap=dict(full_recovery_folds=int(full), n_folds=len(overlaps),
                             mean_overlap=round(float(np.mean(overlaps)), 2)),
    )
    (OUT / "results.json").write_text(json.dumps(results, indent=2))
    np.savez(OUT / "random_null.npz", auc=null_auc, draws=np.array(null_draws),
             m1_pooled=m1["pooled"], m3_pooled=m3["pooled"], seeds=np.arange(n_null))

    # per_site_auc.csv (20 sites × modelos)
    sites = sorted(set(feats.sites))
    with open(OUT / "per_site_auc.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["site", "n", "n_asd", "M0_auc", "M1_auc", "M2_auc", "M3_auc"])
        for s in sites:
            row = [s, m0["per_site"][s]["n"], m0["per_site"][s]["n_asd"]]
            for m in (m0, m1, m2, m3):
                row.append(_fmt(m["per_site"][s]["auc"]))
            w.writerow(row)

    # fold_selection.csv (M3: 7 pares por fold)
    with open(OUT / "fold_selection.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["test_site", "n_overlap_canonical"] + [f"pair{i+1}" for i in range(k)])
        for s in m3["selections"]:
            w.writerow([s["test_site"], s["n_overlap_canonical"]] + s["selected_names"])

    _table_45(results)
    _fig_45(results, null_auc)
    print(f"\n[saved] {OUT}/results.json, per_site_auc.csv, fold_selection.csv, "
          f"random_null.npz, table_45.tex, fig_45.pdf", flush=True)
    return results


def _p(x):
    return "$<$1e-9" if x < 1e-9 else f"{x:.2g}"


def _table_45(res: dict):
    m = res["models"]
    rn = res["random_null"]
    dl = res["stats"]["delong_M1_vs_M0"], res["stats"]["delong_M3_vs_M0"]
    nb = res["stats"]["nadeau_bengio_M1_vs_M0"], res["stats"]["nadeau_bengio_M3_vs_M0"]
    # colunas: p vs M0 (DeLong pooled / Nadeau-Bengio por-fold) e p vs nulo (empírico).
    rows = [
        ("M0", "baseline completo", 19900, m["M0"], "--", "--"),
        ("M1", "7 pares fixos", res["canonical7"]["n"], m["M1"],
         f"{_p(dl[0]['p'])} / {_p(nb[0]['p'])}", _p(rn["p_emp_M1"])),
        ("M2", "36 pares", 36, m["M2"], "--", "--"),
        ("M3", "7 pares re-selec./fold", res["k"], m["M3"],
         f"{_p(dl[1]['p'])} / {_p(nb[1]['p'])}", _p(rn["p_emp_M3"])),
    ]
    body = []
    for tag, desc, nf, mm, pcol, pnull in rows:
        body.append(f"  {tag} & {desc} & {nf} & {mm['pooled']:.3f} & "
                    f"{mm['mean_fold']:.3f} $\\pm$ {mm['std_fold']:.3f} & {pcol} & {pnull} \\\\")
    body.append("  \\midrule")
    body.append(f"  nulo & 7 pares aleat.\\ (mediana [p95]) & {res['k']} & "
                f"{rn['median']:.3f} [{rn['p95']:.3f}] & -- & -- & -- \\\\")
    tex = (
        "% Auto-gerado por sigma.experiments.run_sevenpair — NAO editar a mao.\n"
        "\\begin{table}[t]\n\\centering\\small\n"
        "\\caption{Classifica\\c{c}\\~ao por par de redes sob LOSO (logreg L2, $C=0.01$ fixo, o "
        f"mesmo estimador do baseline). M0 reproduz o baseline (pooled {m['M0']['pooled']:.3f}). "
        "`$p$ vs M0' = DeLong (predi\\c{c}\\~oes pooled) / Nadeau-Bengio (AUC por fold, vari\\^ancia "
        "corrigida; o teste apropriado sob LOSO). `$p$ vs nulo' = $p$ emp\\'irico contra 200 sorteios "
        "de 7 pares aleat\\'orios. O DeLong pooled \\'e anticonservador sob LOSO; a leitura honesta "
        "usa Nadeau-Bengio.}\n"
        "\\label{tab:sevenpair}\n"
        "\\begin{tabular}{@{}llccccc@{}}\n\\toprule\n"
        "Modelo & Features & $n_f$ & AUC pooled & AUC mean-fold $\\pm$ sd "
        "& $p$ vs M0 (DeL./N-B) & $p$ vs nulo \\\\\n"
        "\\midrule\n" + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )
    (OUT / "table_45.tex").write_text(tex)


def _fig_45(res: dict, null_auc: np.ndarray):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    m = res["models"]
    labels = ["M0\n(19900)", "M1\n(7 fix)", "M2\n(36)", "M3\n(7 nested)"]
    vals = [m[k]["pooled"] for k in ("M0", "M1", "M2", "M3")]
    errs = [m[k]["std_fold"] for k in ("M0", "M1", "M2", "M3")]
    colors = ["#4C4C4C", "#1f77b4", "#2ca02c", "#ff7f0e"]

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    # histograma do nulo (AUC pooled dos sorteios aleatórios) como fundo
    axb = ax
    axb.hist(null_auc, bins=24, color="#cccccc", edgecolor="white", alpha=0.85,
             label="nulo: 7 pares aleatórios (200×)")
    p95 = np.percentile(null_auc, 95)
    axb.axvline(p95, color="#888888", ls="--", lw=1, label=f"p95 nulo = {p95:.3f}")
    ymax = axb.get_ylim()[1]
    for v, e, lab, c in zip(vals, errs, labels, colors):
        axb.axvline(v, color=c, lw=2.2)
        axb.text(v, ymax * (0.98 - 0.08 * labels.index(lab)), f" {lab.split(chr(10))[0]}={v:.3f}",
                 color=c, fontsize=9, va="top", ha="left", fontweight="bold")
    axb.set_xlabel("AUC pooled (LOSO)")
    axb.set_ylabel("frequência (sorteios do nulo)")
    axb.set_title("Classificação por par de redes: M0–M3 vs nulo de 7 pares aleatórios")
    axb.legend(loc="upper left", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(OUT / "fig_45.pdf")
    fig.savefig(OUT / "fig_45.png", dpi=150)
    plt.close(fig)


def regen_table_fig():
    """Regenera table_45.tex + fig_45.* a partir de results.json + random_null.npz (sem recomputar)."""
    res = json.loads((OUT / "results.json").read_text())
    null_auc = np.load(OUT / "random_null.npz")["auc"]
    _table_45(res)
    _fig_45(res, null_auc)
    print(f"[table-only] regenerado table_45.tex + fig_45.pdf a partir de results.json", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", default="cc200")
    ap.add_argument("--strategy", default="filt_global")
    ap.add_argument("--n-null", dest="n_null", type=int, default=200)
    ap.add_argument("-k", type=int, default=7)
    ap.add_argument("--table-only", action="store_true",
                    help="regenera tabela/figura de results.json sem recomputar os modelos")
    a = ap.parse_args()
    if a.table_only:
        regen_table_fig()
    else:
        main(atlas=a.atlas, strategy=a.strategy, n_null=a.n_null, k=a.k)
