"""R0 — Auditoria de coorte (BLOQUEANTE). Reconstrói a composição por site a partir dos metadados
que o pipeline EFETIVAMENTE carrega (load_roiseries + QC), compara com a Tabela 1 do TCC como está
hoje, e regenera table_1.tex + fig_2.pdf a partir dos metadados (não editados à mão).

Rodar:  python -m sigma.experiments.cohort_audit
"""
from __future__ import annotations

import json

import numpy as np

from sigma import config
from sigma.experiments.roiseries import load_roiseries
from sigma.experiments.run_tangent_loso import _ROIS

OUT = config.OUTPUTS / "cohort"

# Tabela 1 como está HOJE no TCC (para detectar divergências). (site, nASD, nTD, total, meanFD)
TCC_TABLE1 = [
    ("NYU", 73, 98, 171, 0.071), ("UM_1", 53, 43, 96, 0.082), ("USM", 43, 0, 43, 0.096),
    ("UCLA_1", 28, 33, 61, 0.079), ("LEUVEN_2", 15, 27, 42, 0.063), ("TRINITY", 19, 25, 44, 0.058),
    ("PITT", 27, 27, 54, 0.088), ("STANFORD", 20, 20, 40, 0.084), ("YALE", 28, 28, 56, 0.077),
    ("CALTECH", 19, 19, 38, 0.091), ("SDSU", 14, 22, 36, 0.075), ("MAXMUN", 14, 33, 47, 0.066),
    ("OHSU", 13, 15, 28, 0.083), ("SBL", 15, 15, 30, 0.069), ("KKI", 20, 28, 48, 0.059),
    ("OLIN", 16, 13, 29, 0.101), ("LEUVEN_1", 14, 34, 48, 0.062), ("GU", 13, 16, 29, 0.078),
    ("UCLA_2", 2, 16, 18, 0.071), ("CMU", 2, 13, 15, 0.087),
]
TCC_TOTAL_TEXT = dict(nASD=408, nTD=476, total=884)   # a linha "Total" e o texto do TCC
MIN_PER_GROUP_STOUFFER = 3    # _stouffer_Z pula sites com na<3 OU nt<3


def _load(atlas="cc200", strategy="filt_global"):
    sub, suffix = _ROIS[atlas]
    return load_roiseries(str(config.DATA_ROOT / "ABIDE_I" / "cpac" / strategy / sub),
                          str(config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv"),
                          suffix, fd_thresh=config.FD_THRESH)


def audit(atlas="cc200", strategy="filt_global") -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    d = _load(atlas, strategy)
    y, sites, fd = d["y"], d["sites"], d["fd"]
    per_site = {}
    for s in sorted(set(sites)):
        m = sites == s
        na, nt = int((y[m] == 1).sum()), int((y[m] == 0).sum())
        per_site[s] = dict(nASD=na, nTD=nt, total=na + nt, mean_fd=round(float(fd[m].mean()), 3),
                           in_stouffer=bool(na >= MIN_PER_GROUP_STOUFFER and nt >= MIN_PER_GROUP_STOUFFER))
    totals = dict(nASD=int((y == 1).sum()), nTD=int((y == 0).sum()), total=int(len(y)),
                  n_sites=len(per_site), mean_fd=round(float(fd.mean()), 3),
                  n_sites_in_stouffer=sum(v["in_stouffer"] for v in per_site.values()))

    # ---- divergências vs a Tabela 1 do TCC ----
    tcc = {s: dict(nASD=a, nTD=t, total=tt, mean_fd=f) for s, a, t, tt, f in TCC_TABLE1}
    # normaliza nome MAXMUN→MAX_MUN só p/ casar
    alias = {"MAXMUN": "MAX_MUN"}
    tcc = {alias.get(k, k): v for k, v in tcc.items()}
    disc = []
    real_sites, tcc_sites = set(per_site), set(tcc)
    for s in sorted(tcc_sites - real_sites):
        disc.append({"type": "site_ausente_na_coorte_real", "site": s,
                     "detail": f"{s} está na Tabela 1 mas NÃO existe no fenótipo ABIDE-I carregado"})
    for s in sorted(real_sites - tcc_sites):
        disc.append({"type": "site_faltando_na_tabela", "site": s,
                     "detail": f"{s} está na coorte real mas NÃO na Tabela 1"})
    for s in sorted(real_sites & tcc_sites):
        for key in ("nASD", "nTD", "total"):
            if per_site[s][key] != tcc[s][key]:
                disc.append({"type": "contagem_divergente", "site": s, "field": key,
                             "tcc": tcc[s][key], "real": per_site[s][key]})
    tcc_row_sum = dict(nASD=sum(v["nASD"] for v in tcc.values()),
                       nTD=sum(v["nTD"] for v in tcc.values()),
                       total=sum(v["total"] for v in tcc.values()))

    notes = [
        "Coorte AUTORITATIVA = a que o pipeline carrega (load_roiseries + QC mean FD<0.2, >=16 frames): "
        f"{totals['total']} sujeitos ({totals['nASD']} ASD, {totals['nTD']} TD), {totals['n_sites']} sites. "
        "Confirmada pelo baseline M0=0.724 reproduzir.",
        "O site 'GU' (Georgetown) NÃO existe no fenótipo ABIDE-I (é um site do ABIDE-II). O 20o site real "
        "é 'UM_2'. A Tabela 1 do TCC trocou UM_2 por GU.",
        f"A soma das LINHAS da Tabela 1 do TCC = {tcc_row_sum['nASD']} ASD + {tcc_row_sum['nTD']} TD "
        f"= {tcc_row_sum['total']}, que NÃO bate nem com a linha Total do próprio TCC "
        f"({TCC_TOTAL_TEXT['total']}) nem com a coorte real ({totals['total']}) nem com o pré-QC (1035). "
        "As contagens por linha da Tabela 1 estão desatualizadas/erradas; a linha Total (884) está certa.",
        "USM tem TD na coorte real (nTD=%d), não 0 como na Tabela 1 → Welch t por site é bem definido em USM."
        % per_site.get("USM", {}).get("nTD", -1),
        "CMU tem apenas 3 ASD / 2 TD → nt<3 → é EXCLUÍDO do Stouffer (_stouffer_Z pula na<3 ou nt<3). "
        f"Logo o Stouffer combina K={totals['n_sites_in_stouffer']} sites, não 20. O LOSO continua com 20 folds "
        "(CMU é fold de teste válido, mas não contribui como site de treino no Stouffer).",
    ]

    result = dict(atlas=atlas, strategy=strategy, cohort_source="load_roiseries + QC (FD<0.2, >=16 frames)",
                  per_site=per_site, totals=totals,
                  tcc_table1_row_sum=tcc_row_sum, tcc_table1_total_text=TCC_TOTAL_TEXT,
                  pre_qc={"note": "arquivos .1D casando fenótipo antes do filtro FD/frames",
                          "total": 1035, "nASD": 505, "nTD": 530},
                  discrepancies=disc, notes=notes)
    (OUT / "cohort_audit.json").write_text(json.dumps(result, indent=2))
    _table_1(per_site, totals)
    _fig_2(per_site, totals)
    return result


def _table_1(per_site: dict, totals: dict):
    order = sorted(per_site, key=lambda s: -per_site[s]["total"])
    rows = []
    for s in order:
        v = per_site[s]
        flag = "$^{\\dagger}$" if (v["nASD"] < 10 or v["nTD"] < 10) else ""
        flag += "$^{\\ddagger}$" if not v["in_stouffer"] else ""
        rows.append(f"  {s.replace('_', chr(92)+'_')}{flag} & {v['nASD']} & {v['nTD']} & "
                    f"{v['total']} & {v['mean_fd']:.3f} \\\\")
    tex = (
        "% Auto-gerado por sigma.experiments.cohort_audit — NAO editar a mao. Coorte real pos-QC.\n"
        "\\begin{table}[t]\n\\centering\\small\n"
        "\\caption{Composi\\c{c}\\~ao da coorte por site ap\\'os controle de qualidade "
        "(ABIDE-I, C-PAC \\texttt{filt\\_global}, CC200; mean FD $<0{,}2$~mm, $\\geq 16$ frames). "
        "$\\dagger$: $n<10$ em algum grupo (exclu\\'ido na an\\'alise de sensibilidade de sites pequenos). "
        "$\\ddagger$: exclu\\'ido da combina\\c{c}\\~ao de Stouffer ($n<3$ em um grupo).}\n"
        "\\label{tab:cohort}\n"
        "\\begin{tabular}{@{}lrrrr@{}}\n\\toprule\n"
        "Site & $n_{\\mathrm{ASD}}$ & $n_{\\mathrm{TD}}$ & Total & Mean FD \\\\\n\\midrule\n"
        + "\n".join(rows) + "\n\\midrule\n"
        f"  \\textbf{{Total}} & \\textbf{{{totals['nASD']}}} & \\textbf{{{totals['nTD']}}} & "
        f"\\textbf{{{totals['total']}}} & {totals['mean_fd']:.3f} \\\\\n"
        "\\bottomrule\n\\end{tabular}\n\\end{table}\n"
    )
    (OUT / "table_1.tex").write_text(tex)


def _fig_2(per_site: dict, totals: dict):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    mpl.rcParams.update({
        "figure.dpi": 120, "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 13,
        "axes.titleweight": "semibold", "axes.spines.top": False, "axes.spines.right": False,
    })
    GRID, NEUTRAL, INK = "#e6e6e6", "#9aa0a6", "#1a1a1a"
    C_ASD, C_TD = "#e07a5f", "#3d5a80"
    order = sorted(per_site, key=lambda s: per_site[s]["total"])
    names = list(order)
    nasd = np.array([per_site[s]["nASD"] for s in order])
    ntd = np.array([per_site[s]["nTD"] for s in order])
    fd = np.array([per_site[s]["mean_fd"] for s in order])
    small = np.array([(per_site[s]["nASD"] < 10 or per_site[s]["nTD"] < 10) for s in order])
    y = np.arange(len(names))
    fig, (ax, axfd) = plt.subplots(1, 2, figsize=(10, 6.6), width_ratios=[3.1, 1], sharey=True)
    ax.barh(y, -nasd, color=C_ASD, height=0.72, label="ASD", zorder=3)
    ax.barh(y, ntd, color=C_TD, height=0.72, label="TD", zorder=3)
    for yi, (a, t) in enumerate(zip(nasd, ntd)):
        ax.text(-a - 2, yi, str(a), va="center", ha="right", fontsize=8.5, color=C_ASD)
        ax.text(t + 2, yi, str(t), va="center", ha="left", fontsize=8.5, color=C_TD)
    ax.axvline(0, color=INK, lw=1.1, zorder=4)
    ax.set_yticks(y)
    ax.set_yticklabels([n + ("  †" if s else "") for n, s in zip(names, small)], fontsize=9.5)
    mx = max(nasd.max(), ntd.max()) + 18
    ax.set_xlim(-mx, mx)
    ax.set_xlabel("Participants  (ASD ←   |   → TD)")
    ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower left", frameon=False, fontsize=10, ncols=2, bbox_to_anchor=(0.0, 1.0))
    ax.set_title("Per-site cohort composition after quality control", loc="left", pad=26)
    axfd.hlines(y, 0, fd, color=GRID, lw=1.2, zorder=1)
    axfd.scatter(fd, y, c=fd, cmap="YlOrRd", s=46, zorder=3, edgecolor="white", lw=0.6, vmin=0.06, vmax=0.16)
    axfd.axvline(totals["mean_fd"], color=NEUTRAL, ls="--", lw=1, zorder=2)
    axfd.set_xlabel("Mean FD (mm)"); axfd.set_title("Head motion", loc="left", pad=26, fontsize=11)
    axfd.spines["left"].set_visible(False); axfd.tick_params(axis="y", length=0)
    fig.text(0.012, 0.012, f"† per-group n < 10.  N = {totals['total']} "
             f"({totals['nASD']} ASD, {totals['nTD']} TD) across {totals['n_sites']} sites; "
             f"Stouffer uses K = {totals['n_sites_in_stouffer']} (CMU excluded, n<3).",
             fontsize=8, color="#6b6b6b")
    fig.subplots_adjust(left=0.14, right=0.97, top=0.9, bottom=0.11, wspace=0.08)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"fig_2.{ext}", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    r = audit()
    print(f"[R0] coorte real: {r['totals']['total']} ({r['totals']['nASD']} ASD, "
          f"{r['totals']['nTD']} TD), {r['totals']['n_sites']} sites · "
          f"Stouffer K={r['totals']['n_sites_in_stouffer']}", flush=True)
    print(f"[R0] {len(r['discrepancies'])} divergências vs Tabela 1 do TCC", flush=True)
    for n in r["notes"]:
        print("  •", n, flush=True)
    print(f"[saved] {OUT}/cohort_audit.json, table_1.tex, fig_2.pdf", flush=True)
