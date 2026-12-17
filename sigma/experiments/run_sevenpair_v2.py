"""R1–R4 — Orquestrador v2 da classificação por par de redes, com seleção de C por fold
(GroupKFold por site) e M3b (FD-residualização no critério de seleção). Gera results_v2.json,
fold_selection_v2.csv, random_null_v2.npz, table_45.tex (v2) e fig_45.pdf (v2).

  python -m sigma.experiments.run_sevenpair_v2 --n-null 200

GATE: M0-fix deve continuar em pooled 0,724 ± 0,002.
"""
from __future__ import annotations

import argparse
import csv
import json

import numpy as np

from sigma import config
from sigma.experiments.sevenpair_data import PAIR_NAMES, SevenPairFeatureTools
from sigma.experiments.sevenpair_models import C_FIXED, C_GRID, SevenPairModelTools

OUT = config.OUTPUTS / "sevenpair"
M0_TARGET, M0_TOL = 0.724, 0.002


def _pemp(null, val):
    return float((1 + (null >= val).sum()) / (len(null) + 1))


def main(atlas="cc200", strategy="filt_global", n_null=200, k=7):
    OUT.mkdir(parents=True, exist_ok=True)
    feats = SevenPairFeatureTools(atlas, strategy).load()
    X36 = feats.features_36()
    canon = feats.canonical7()
    cidx = canon["indices"]
    y = feats.y
    mdl = SevenPairModelTools(feats, C=C_FIXED)
    print(f"[v2] N={len(y)} · grade C={C_GRID.round(4).tolist()}", flush=True)

    # ---- M0-fix (GATE) + M0-cv -------------------------------------------
    print("[M0-fix] 19900 arestas, C=0.01 ...", flush=True)
    m0fix = mdl._loso(feats.X_edges, C=C_FIXED)
    print(f"[M0-fix] pooled={m0fix['pooled']} mean-fold={m0fix['mean_fold']}±{m0fix['std_fold']}", flush=True)
    if abs(m0fix["pooled"] - M0_TARGET) > M0_TOL:
        raise SystemExit(f"GATE FALHOU: M0-fix pooled={m0fix['pooled']} != {M0_TARGET}±{M0_TOL}")
    print("[M0-fix] GATE OK", flush=True)
    print("[M0-cv] 19900 arestas, C por CV (lento) ...", flush=True)
    m0cv = mdl._loso(feats.X_edges, grid=C_GRID)
    print(f"[M0-cv] pooled={m0cv['pooled']} C_median={m0cv['C_median']} C_unique={m0cv['C_unique']}", flush=True)

    # ---- M1 fix/cv, M2-cv -------------------------------------------------
    print("[M1-fix/M1-cv/M2-cv] ...", flush=True)
    m1fix = mdl._loso(X36[:, cidx], C=C_FIXED)
    m1cv = mdl._loso(X36[:, cidx], grid=C_GRID)
    m2cv = mdl._loso(X36, grid=C_GRID)

    # ---- M3a (|T_uv|) e M3b (|T_uv| com FD na seleção), ambos C-cv --------
    print("[M3a-cv] seleção |T_uv| ...", flush=True)
    m3a = mdl.m3_nested(X36, k=k, residualize_fd=False, grid=C_GRID)
    print("[M3b-cv] seleção |T_uv| com FD-residualização ...", flush=True)
    m3b = mdl.m3_nested(X36, k=k, residualize_fd=True, grid=C_GRID)

    for tag, m in [("M0-cv", m0cv), ("M1-fix", m1fix), ("M1-cv", m1cv), ("M2-cv", m2cv),
                   ("M3a-cv", m3a), ("M3b-cv", m3b)]:
        extra = ""
        if "n_salience_dmn" in m:
            extra = f" · overlap={m['mean_overlap']}/7 · Sal×DMN={m['n_salience_dmn']}/20"
        print(f"[{tag}] pooled={m['pooled']} mean-fold={m['mean_fold']}±{m['std_fold']} "
              f"C_med={m.get('C_median')}{extra}", flush=True)

    # ---- nulos: fixo (p/ M1-fix) e CV (p/ os modelos cv) ------------------
    print(f"[null-cv] {n_null} sorteios, C por CV ...", flush=True)
    null_cv, draws = mdl.random_null(X36, n_draws=n_null, k=k, seed_base=0, grid=C_GRID)
    print(f"[null-fix] {n_null} sorteios, C=0.01 ...", flush=True)
    null_fix, _ = mdl.random_null(X36, n_draws=n_null, k=k, seed_base=0, grid=None)

    # ---- estatística: cada modelo vs seu M0 de referência -----------------
    def cmp(m, base):
        return dict(delong=mdl.delong(y, m["probs"], base["probs"]),
                    nb=mdl.nadeau_bengio(m["fold_auc"], base["fold_auc"], base["n_train"], base["n_test"]))
    stats = {
        "M1-fix_vs_M0-fix": cmp(m1fix, m0fix),
        "M1-cv_vs_M0-cv": cmp(m1cv, m0cv),
        "M2-cv_vs_M0-cv": cmp(m2cv, m0cv),
        "M3a-cv_vs_M0-cv": cmp(m3a, m0cv),
        "M3b-cv_vs_M0-cv": cmp(m3b, m0cv),
    }
    pnull = {
        "M1-fix": _pemp(null_fix, m1fix["pooled"]),
        "M1-cv": _pemp(null_cv, m1cv["pooled"]),
        "M3a-cv": _pemp(null_cv, m3a["pooled"]),
        "M3b-cv": _pemp(null_cv, m3b["pooled"]),
    }
    print("[stats]", {k2: (round(v["delong"]["p"], 4), round(v["nb"]["p"], 4)) for k2, v in stats.items()}, flush=True)
    print("[p vs nulo]", {k2: round(v, 4) for k2, v in pnull.items()}, flush=True)

    # ---- serialização -----------------------------------------------------
    def slim(m):
        return {kk: vv for kk, vv in m.items() if kk not in ("probs", "selections")}
    models = {"M0-fix": slim(m0fix), "M0-cv": slim(m0cv), "M1-fix": slim(m1fix), "M1-cv": slim(m1cv),
              "M2-cv": slim(m2cv), "M3a-cv": slim(m3a), "M3b-cv": slim(m3b)}
    results = dict(
        atlas=atlas, strategy=strategy, k=k, N=int(len(y)), C_grid=C_GRID.tolist(),
        canonical7=canon, m0_gate=dict(target=M0_TARGET, pooled=m0fix["pooled"], passed=True),
        models=models, stats=stats,
        random_null=dict(n_draws=n_null,
                         cv=dict(median=round(float(np.median(null_cv)), 4),
                                 p95=round(float(np.percentile(null_cv, 95)), 4),
                                 max=round(float(null_cv.max()), 4)),
                         fixed=dict(median=round(float(np.median(null_fix)), 4),
                                    p95=round(float(np.percentile(null_fix, 95)), 4),
                                    max=round(float(null_fix.max()), 4)),
                         p_emp=pnull),
        m3_selection=dict(
            M3a=dict(mean_overlap=m3a["mean_overlap"], full_recovery=m3a["full_recovery_folds"],
                     n_salience_dmn=m3a["n_salience_dmn"]),
            M3b=dict(mean_overlap=m3b["mean_overlap"], full_recovery=m3b["full_recovery_folds"],
                     n_salience_dmn=m3b["n_salience_dmn"])),
    )
    (OUT / "results_v2.json").write_text(json.dumps(results, indent=2))
    np.savez(OUT / "random_null_v2.npz", auc_cv=null_cv, auc_fix=null_fix, draws=np.array(draws),
             seeds=np.arange(n_null))

    # fold_selection_v2.csv — M3a vs M3b lado a lado
    with open(OUT / "fold_selection_v2.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["test_site", "M3a_overlap", "M3a_salDMN", "M3a_pairs",
                    "M3b_overlap", "M3b_salDMN", "M3b_pairs"])
        for sa, sb in zip(m3a["selections"], m3b["selections"]):
            w.writerow([sa["test_site"], sa["n_overlap_canonical"], int(sa["has_salience_dmn"]),
                        ";".join(sa["selected_names"]),
                        sb["n_overlap_canonical"], int(sb["has_salience_dmn"]),
                        ";".join(sb["selected_names"])])

    # per_site_auc_v2.csv
    sites = sorted(set(feats.sites))
    with open(OUT / "per_site_auc_v2.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        cols = ["M0-fix", "M0-cv", "M1-fix", "M1-cv", "M2-cv", "M3a-cv", "M3b-cv"]
        w.writerow(["site", "n", "n_asd"] + [f"{c}_auc" for c in cols])
        mm = dict(zip(cols, [m0fix, m0cv, m1fix, m1cv, m2cv, m3a, m3b]))
        for s in sites:
            row = [s, m0fix["per_site"][s]["n"], m0fix["per_site"][s]["n_asd"]]
            row += [("" if mm[c]["per_site"][s]["auc"] is None else mm[c]["per_site"][s]["auc"]) for c in cols]
            w.writerow(row)

    _table_45(results)
    _fig_45(results, null_cv)
    print(f"\n[saved] {OUT}/results_v2.json, fold_selection_v2.csv, per_site_auc_v2.csv, "
          f"random_null_v2.npz, table_45.tex, fig_45.pdf", flush=True)
    return results


def _p(x):
    return "$<$1e-9" if x < 1e-9 else f"{x:.2g}"


def _table_45(res):
    m = res["models"]; st = res["stats"]; rn = res["random_null"]
    pe = rn["p_emp"]
    def dl(key): return _p(st[key]["delong"]["p"])
    def nb(key): return _p(st[key]["nb"]["p"])
    rows = [
        ("M0-fix", "19.900 arestas ($C{=}0{,}01$)", 19900, m["M0-fix"], "--", "--", "--"),
        ("M0-cv", "19.900 arestas (CV)", 19900, m["M0-cv"], "--", "--", "--"),
        ("M1-fix", "7 pares ($C{=}0{,}01$)", 7, m["M1-fix"], dl("M1-fix_vs_M0-fix"),
         nb("M1-fix_vs_M0-fix"), _p(pe["M1-fix"])),
        ("M1-cv", "7 pares (CV)", 7, m["M1-cv"], dl("M1-cv_vs_M0-cv"), nb("M1-cv_vs_M0-cv"),
         _p(pe["M1-cv"])),
        ("M2-cv", "36 pares (CV)", 36, m["M2-cv"], dl("M2-cv_vs_M0-cv"), nb("M2-cv_vs_M0-cv"), "--"),
        ("M3a-cv", "7 re-selec. $|T|$ (CV)", 7, m["M3a-cv"], dl("M3a-cv_vs_M0-cv"),
         nb("M3a-cv_vs_M0-cv"), _p(pe["M3a-cv"])),
        ("M3b-cv", "7 re-selec. $|T|$+FD (CV)", 7, m["M3b-cv"], dl("M3b-cv_vs_M0-cv"),
         nb("M3b-cv_vs_M0-cv"), _p(pe["M3b-cv"])),
    ]
    body = [f"  {t} & {d} & {nf} & {mm['pooled']:.3f} & {mm['mean_fold']:.3f} $\\pm$ {mm['std_fold']:.3f} "
            f"& {pc} & {pn} & {pnull} \\\\" for t, d, nf, mm, pc, pn, pnull in rows]
    body.append("  \\midrule")
    body.append(f"  nulo (CV) & 7 aleat.\\ mediana [p95] & 7 & {rn['cv']['median']:.3f} "
                f"[{rn['cv']['p95']:.3f}] & -- & -- & -- \\\\")
    tex = (
        "% Auto-gerado por sigma.experiments.run_sevenpair_v2 — NAO editar a mao.\n"
        "\\begin{table}[t]\n\\centering\\small\n"
        "\\caption{Classifica\\c{c}\\~ao por par de redes sob LOSO. `-fix' = $C=0{,}01$ (baseline); "
        "`-cv' = $C$ por valida\\c{c}\\~ao interna GroupKFold-por-site (grade $10^{-4}$--$10^{2}$). "
        "M3a seleciona por $|T_{uv}|$; M3b adiciona regress\\~ao de FD ao crit\\'erio (features brutas). "
        "$p$ vs M0: DeLong (pooled) e Nadeau-Bengio (por fold; teste apropriado sob LOSO). "
        "$p$ vs nulo: emp\\'irico contra 200 sorteios de 7 pares (mesmo regime de $C$).}\n"
        "\\label{tab:sevenpair}\n"
        "\\begin{tabular}{@{}llcccccc@{}}\n\\toprule\n"
        "Modelo & Features & $n_f$ & AUC pooled & AUC mean-fold $\\pm$ sd "
        "& $p$ DeLong & $p$ N-B & $p$ nulo \\\\\n\\midrule\n"
        + "\n".join(body) + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )
    (OUT / "table_45.tex").write_text(tex)


def _fig_45(res, null_cv):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    m = res["models"]
    keys = ["M0-cv", "M1-cv", "M2-cv", "M3a-cv", "M3b-cv"]
    colors = ["#4C4C4C", "#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    ax.hist(null_cv, bins=24, color="#cccccc", edgecolor="white", alpha=0.85,
            label="nulo: 7 pares aleatórios (CV, 200×)")
    p95 = np.percentile(null_cv, 95)
    ax.axvline(p95, color="#888888", ls="--", lw=1, label=f"p95 nulo = {p95:.3f}")
    ymax = ax.get_ylim()[1]
    for i, (kk, c) in enumerate(zip(keys, colors)):
        v = m[kk]["pooled"]
        ax.axvline(v, color=c, lw=2.2)
        ax.text(v, ymax * (0.98 - 0.075 * i), f" {kk}={v:.3f}", color=c, fontsize=8.5,
                va="top", ha="left", fontweight="bold")
    ax.set_xlabel("AUC pooled (LOSO)")
    ax.set_ylabel("frequência (sorteios do nulo)")
    ax.set_title("Classificação por par de redes (v2, C por CV) vs nulo de 7 pares aleatórios")
    ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(OUT / "fig_45.pdf"); fig.savefig(OUT / "fig_45.png", dpi=150)
    plt.close(fig)


def regen_table_fig():
    res = json.loads((OUT / "results_v2.json").read_text())
    null_cv = np.load(OUT / "random_null_v2.npz")["auc_cv"]
    _table_45(res); _fig_45(res, null_cv)
    print("[table-only] regenerado de results_v2.json", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", default="cc200")
    ap.add_argument("--strategy", default="filt_global")
    ap.add_argument("--n-null", dest="n_null", type=int, default=200)
    ap.add_argument("-k", type=int, default=7)
    ap.add_argument("--table-only", action="store_true")
    a = ap.parse_args()
    regen_table_fig() if a.table_only else main(atlas=a.atlas, strategy=a.strategy, n_null=a.n_null, k=a.k)
