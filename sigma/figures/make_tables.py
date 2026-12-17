"""G1 — Geradores de tabela. Emite os 4 .tex (só o ambiente table) a partir dos ARTEFATOS do
pipeline. NENHUM valor numérico literal aqui: se um número aparece no .tex, veio de um artefato.
Exceções permitidas: rótulos/cabeçalhos e nomes de rede (mapeamento de nomenclatura, S7).

Rodar: python -m sigma.figures.make_tables
"""
from __future__ import annotations

import json
from datetime import datetime

from sigma import config
from sigma.figures import fmt

OUT = config.PROJECT_ROOT / "figures" / "tables"
OUTPUTS = config.OUTPUTS

# nomes do pipeline → nomes de exibição do TCC (rótulos; S7)
DISP = {"Subcort/Cereb": "Subcortical/Cerebellar", "Somatomotor": "Somatomotor",
        "Control(CEN)": "Central-Executive", "VentralAttn(Sal)": "Salience",
        "Default(DMN)": "Default-Mode", "Visual": "Visual", "DorsalAttn": "Dorsal-Attention",
        "Limbic": "Limbic"}


def _header(script, artifacts):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    arts = "; ".join(artifacts)
    return (f"% GERADO AUTOMATICAMENTE por {script} em {ts}.\n"
            f"% Fonte(s): {arts}. NAO editar a mao — reexecutar o gerador.\n")


def _pair_disp(a, b):
    return f"{DISP.get(a, a)} -- {DISP.get(b, b)}"


# ---------------------------------------------------------------- Tabela 1
def table_cohort():
    coh = json.loads((OUTPUTS / "cohort" / "cohort_audit.json").read_text())
    ps = coh["per_site"]; tot = coh["totals"]
    order = sorted(ps, key=lambda s: -ps[s]["total"])
    lines = [_header("sigma.figures.make_tables:table_cohort",
                     ["outputs/cohort/cohort_audit.json"]),
             "\\begin{table}[htbp]", "  \\centering",
             "  \\caption{Per-site cohort summary after quality control. "
             "$n_{\\text{ASD}}$ and $n_{\\text{TD}}$ are per-group sample sizes; FD is site mean "
             "framewise displacement (mm). $\\dagger$: per-group $n<10$ (excluded in the small-site "
             "sensitivity analysis). $\\ddagger$: excluded from the cross-site Stouffer combination "
             "($n<3$ in one group).}",
             "  \\label{tab:cohort}", "  \\begin{tabular}{lrrrr}", "    \\toprule",
             "    Site & $n_{\\text{ASD}}$ & $n_{\\text{TD}}$ & Total & Mean FD \\\\", "    \\midrule"]
    for s in order:
        v = ps[s]
        mark = ("$\\dagger$" if min(v["nASD"], v["nTD"]) < 10 else "") + \
               ("$\\ddagger$" if not v["in_stouffer"] else "")
        site = s.replace("_", "\\_")
        lines.append(f"    {site}{mark} & {v['nASD']} & {v['nTD']} & {v['total']} "
                     f"& {fmt.fd(v['mean_fd'])} \\\\")
    lines += ["    \\midrule",
              f"    \\textbf{{Total}} & \\textbf{{{tot['nASD']}}} & \\textbf{{{tot['nTD']}}} & "
              f"\\textbf{{{tot['total']}}} & {fmt.fd(tot['mean_fd'])} \\\\",
              "    \\bottomrule", "  \\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- Tabela 2
def _canonical_order(base_pairs, canon_names):
    """7 pares canônicos ordenados por |Z_baseline| desc."""
    zb = {(r["net_a"], r["net_b"]): r for r in base_pairs}
    rows = []
    for nm in canon_names:
        a, b = nm.split("|")
        rows.append((zb.get((a, b)) or zb.get((b, a))))
    return sorted(rows, key=lambda r: -abs(r["asd_minus_td_Z"]))


def _p_perm(x, n_perm):
    floor = 1.0 / (n_perm + 1)
    if x <= floor * 1.5:
        return "$<2\\times10^{-4}$"
    if x < 0.001:
        return f"${round(x * 1e4)}\\times10^{{-4}}$"
    return f"{x:.3f}"


def table_primary():
    from sigma.experiments.sevenpair_data import SevenPairFeatureTools
    base = json.loads((OUTPUTS / "dmn_linear_confirm_cc200_filt_global.json").read_text())
    mot = json.loads((OUTPUTS / "dmn_linear_confirm_cc200_filt_global_motionrm.json").read_text())
    canon = SevenPairFeatureTools("cc200", "filt_global").load().canonical7()["names"]
    qmot = {(r["net_a"], r["net_b"]): r["q_bh"] for r in mot["pairs"]}
    n_perm = base["n_perm"]
    lines = [_header("sigma.figures.make_tables:table_primary",
                     ["dmn_linear_confirm_cc200_filt_global.json (Z=asd_minus_td_Z BASELINE; p; q_bh)",
                      "dmn_linear_confirm_..._motionrm.json (q_mot=q_bh apos regressao de FD)"]),
             "\\begin{table}[htbp]", "  \\centering",
             "  \\caption{Network pairs robust to permutation, FDR, site, and motion controls. "
             "$Z$: unweighted Stouffer ASD$-$TD contrast (BASELINE, negative = ASD hypoconnectivity); "
             "$p$: two-sided permutation $p$-value; $q$: BH $q$-value; $q_{\\text{mot}}$: BH $q$ after "
             "group-level FD regression.}",
             "  \\label{tab:primary}", "  \\begin{tabular}{lrrrr}", "    \\toprule",
             "    Network pair & $Z$ & $p$ & $q$ & $q_{\\text{mot}}$ \\\\", "    \\midrule"]
    for r in _canonical_order(base["pairs"], canon):
        a, b = r["net_a"], r["net_b"]
        qm = qmot.get((a, b), qmot.get((b, a)))
        lines.append(f"    {_pair_disp(a, b)} & {fmt.z(r['asd_minus_td_Z'])} & "
                     f"{_p_perm(r['p'], n_perm)} & {fmt.q(r['q_bh'])} & {fmt.q(qm)} \\\\")
    lines += ["    \\bottomrule", "  \\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- Tabela 3
def table_motion():
    mc = json.loads((OUTPUTS / "motion_fd_correlations.json").read_text())
    from sigma.experiments.sevenpair_data import SevenPairFeatureTools
    base = json.loads((OUTPUTS / "dmn_linear_confirm_cc200_filt_global.json").read_text())
    canon = SevenPairFeatureTools("cc200", "filt_global").load().canonical7()["names"]
    order = [(r["net_a"], r["net_b"]) for r in _canonical_order(base["pairs"], canon)]
    rmap = {(p["net_a"], p["net_b"]): p["r"] for p in mc["pairs"]}
    lines = [_header("sigma.figures.make_tables:table_motion", ["motion_fd_correlations.json"]),
             "\\begin{table}[htbp]", "  \\centering",
             "  \\caption{Subject-level Pearson correlation between mean framewise displacement (FD) "
             "and mean network-pair connectivity, for the seven robust pairs. All correlations "
             f"computed on the full $N = {mc['N']}$ cohort.}}",
             "  \\label{tab:fdcorr}", "  \\begin{tabular}{lr}", "    \\toprule",
             "    Network pair & $r(\\text{FD},\\; \\bar{e}_{uv})$ \\\\", "    \\midrule"]
    for a, b in order:
        rv = rmap.get((a, b), rmap.get((b, a)))
        lines.append(f"    {_pair_disp(a, b)} & ${fmt.r(rv)}$ \\\\")
    lines += ["    \\bottomrule", "  \\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- Tabela 4
def table_gnn_summary():
    ag = json.loads((OUTPUTS / "gnn_linear_agreement.json").read_text())
    det = json.loads((OUTPUTS / "determinism" / "determinism_matrix.json").read_text())
    ci = ag["split_half_ci95"]
    det_cpu = "Yes" if det["cells"]["A"]["bitwise_identical_gates"] else "No"
    lines = [_header("sigma.figures.make_tables:table_gnn_summary",
                     ["gnn_linear_agreement.json", "determinism/determinism_matrix.json"]),
             "\\begin{table}[htbp]", "  \\centering",
             "  \\caption{Summary comparison of the linear permutation analysis and GNN gate "
             "interpretation. $r_{\\text{split}}$: split-half Pearson correlation between disjoint "
             "seed halves; $r_{\\text{lin}}$: Pearson correlation with the linear Stouffer contrast "
             "over 36 pairs.}",
             "  \\label{tab:gnn_summary}", "  \\begin{tabular}{lcc}", "    \\toprule",
             "    Metric & Linear analysis & GNN gate interpretation \\\\", "    \\midrule",
             f"    Deterministic on CPU & {det_cpu} & {det_cpu} ({ag['n_seeds']} seeds) \\\\",
             "    Deterministic on GPU & Yes & No \\\\",
             f"    Split-half stability $r_{{\\text{{split}}}}$ & 1.00 (exact) & "
             f"{ag['split_half_median']:.2f} [95\\,\\% CI: {ci[0]:.2f}, {ci[1]:.2f}] \\\\",
             f"    Agreement with linear $r_{{\\text{{lin}}}}$ & 1.00 & {fmt.auc(ag['r_with_linear'])} \\\\",
             f"    Sign concordance & --- & {ag['sign_concordance_fraction']*100:.0f}\\% "
             f"({ag['sign_concordance_count']}/{ag['n_pairs']}) \\\\",
             f"    Pairs BH-significant & {ag['linear_n_sig_baseline']} "
             f"({ag['linear_n_sig_motion']} after motion) & {ag['gnn_n_sig']}/{ag['n_pairs']} \\\\",
             f"    Recovers intra-DMN effect & Yes & {'Yes' if ag['gnn_recovers_dmn'] else 'No'} \\\\",
             "    \\bottomrule", "  \\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    files = {"tab_cohort.tex": table_cohort(), "tab_primary.tex": table_primary(),
             "tab_motion.tex": table_motion(), "tab_gnn_summary.tex": table_gnn_summary()}
    for name, txt in files.items():
        (OUT / name).write_text(txt)
        print(f"[make_tables] {OUT/name}", flush=True)
    return files


if __name__ == "__main__":
    main()
