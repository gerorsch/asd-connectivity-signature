"""T0 — Inventário de proveniência das Tabelas e Figuras do TCC. Para cada artefato: script gerador,
fonte de dados, se usa o loader canônico, mtimes. Marca RISCO ALTO quando: (a) sem gerador;
(b) lê dados por caminho != loader canônico (ou hardcoded); (c) artefato mais antigo que o gerador.

Rodar: python -m sigma.experiments.build_provenance
"""
from __future__ import annotations

import json
from pathlib import Path

from sigma import config

OUT = config.OUTPUTS / "audit"
SIG = config.PROJECT_ROOT
OUTP = config.OUTPUTS

# Inventário curado: (id, tipo, artefato_no_tcc, gerador, fonte_dados, usa_loader_canonico, hardcoded)
INVENTORY = [
    # ---- TABELAS (todas hardcoded no .tex; sem script gerador) ----
    ("Table 1", "table", "chapters/04_results.tex :: tab:cohort", "NENHUM (hardcoded no .tex)",
     "hand-typed; deveria vir de cohort_audit.py", False, True),
    ("Table 2", "table", "chapters/04_results.tex :: tab:primary", "NENHUM (hardcoded no .tex)",
     "dmn_linear_confirm_cc200_filt_global.json (transcrito à mão)", False, True),
    ("Table 3", "table", "chapters/04_results.tex :: tab:motion", "NENHUM (hardcoded no .tex)",
     "correlações FD (transcritas à mão; divergem da fig_C e do recompute)", False, True),
    ("Table 4", "table", "chapters/04_results.tex :: tab:gnn_summary", "NENHUM (hardcoded no .tex)",
     "confirm_structure_cc200_filt_global.json (transcrito à mão)", False, True),
    # ---- FIGURAS ----
    ("Fig 1", "figure", "secoes/fig_E_pipeline.pdf", "sigma/figures/make_monograph_figs.py",
     "diagrama (sem dados)", False, True),
    ("Fig 2", "figure", "figuras/fig_A_cohort_per_site.pdf", "sigma/figures/make_monograph_figs.py",
     "valores por site HARDCODED no script (não lê o loader)", False, True),
    ("Fig 3", "figure", "figuras/fig_brain_systems.png", "sigma/figures/plot_brain_systems.py",
     "atlas Yeo (build_yeo_for_atlas)", True, False),
    ("Fig 4", "figure", "figuras/fig_network_contrast_asd.png", "sigma/figures/plot_linear_matrix.py",
     "dmn_linear_confirm_*.json (lido do artefato)", True, False),
    ("Fig 5", "figure", "figuras/fig_B_seven_pair_effects.pdf", "sigma/figures/make_monograph_figs.py",
     "7 valores Z HARDCODED no script", False, True),
    ("Fig 6", "figure", "figuras/fig_C_fd_correlations.pdf", "sigma/figures/make_monograph_figs.py",
     "7 correlações FD HARDCODED no script (corretas, batem o recompute)", False, True),
    ("Fig 7", "figure", "figuras/fig_D_linear_vs_gnn.pdf", "sigma/figures/make_monograph_figs.py",
     "métricas GNN-vs-linear HARDCODED no script", False, True),
    ("Fig 8", "figure", "figuras/fig_45_sevenpair.pdf", "sigma/experiments/run_sevenpair_v2.py",
     "results_v2.json (lido do artefato)", True, False),
    ("Fig 9", "figure", "figuras/fig_brain_connectome.png", "sigma/figures/plot_brain_connectome.py",
     "dmn_linear_confirm_*.json", True, False),
]

# artefato de saída de cada gerador (para checar mtime)
GEN_ARTIFACT = {
    "fig_A_cohort_per_site.pdf": OUTP / "fig_A_cohort_per_site.pdf",
    "fig_B_seven_pair_effects.pdf": OUTP / "fig_B_seven_pair_effects.pdf",
    "fig_C_fd_correlations.pdf": OUTP / "fig_C_fd_correlations.pdf",
    "fig_D_linear_vs_gnn.pdf": OUTP / "fig_D_linear_vs_gnn.pdf",
    "fig_E_pipeline.pdf": OUTP / "fig_E_pipeline.pdf",
    "fig_network_contrast_asd.png": OUTP / "fig_network_contrast_asd.png",
    "fig_45_sevenpair.pdf": OUTP / "sevenpair" / "fig_45.pdf",
}


def _mtime(p: Path):
    return p.stat().st_mtime if p.exists() else None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    records, md = [], ["# T0 — Proveniência de Tabelas e Figuras\n",
                       "| ID | Tipo | Artefato | Gerador | Loader canônico | Hardcoded | Risco |",
                       "|---|---|---|---|---|---|---|"]
    for (id_, typ, art, gen, src, canon, hard) in INVENTORY:
        base = art.split("::")[-1].strip().split("/")[-1]
        gen_path = SIG.parent / gen if gen.startswith("sigma") else None
        gen_mtime = _mtime(gen_path) if gen_path else None
        out_art = GEN_ARTIFACT.get(base)
        art_mtime = _mtime(out_art) if out_art else None
        older = (gen_mtime and art_mtime and art_mtime < gen_mtime)
        reasons = []
        if gen.startswith("NENHUM"):
            reasons.append("sem script gerador (a)")
        if not canon:
            reasons.append("não usa loader canônico / hardcoded (b)")
        if older:
            reasons.append("artefato mais antigo que o gerador (c)")
        risk = "ALTO" if reasons else "ok"
        rec = dict(id=id_, type=typ, artifact=art, generator=gen, data_source=src,
                   uses_canonical_loader=canon, hardcoded=hard,
                   generator_mtime=gen_mtime, artifact_mtime=art_mtime,
                   artifact_older_than_generator=bool(older),
                   risk=risk, risk_reasons=reasons)
        records.append(rec)
        md.append(f"| {id_} | {typ} | {base} | {gen.split('(')[0].strip()} | "
                  f"{'sim' if canon else 'NÃO'} | {'sim' if hard else 'não'} | "
                  f"{'**ALTO**' if risk=='ALTO' else 'ok'} |")

    high = [r for r in records if r["risk"] == "ALTO"]
    md.insert(1, f"\n**{len(high)}/{len(records)} artefatos marcados RISCO ALTO.** "
                 "Causa dominante: tabelas hardcoded no `.tex` e figuras A/B/C/D/E com valores "
                 "hardcoded em `make_monograph_figs.py` (não lidos dos artefatos do pipeline).\n")
    md.append("\n## Detalhe dos RISCO ALTO\n")
    for r in high:
        md.append(f"- **{r['id']}** ({r['artifact']}): {', '.join(r['risk_reasons'])}. "
                  f"Fonte: {r['data_source']}.")
    (OUT / "provenance.json").write_text(json.dumps(records, indent=2))
    (OUT / "provenance.md").write_text("\n".join(md))
    print(f"[T0] {len(records)} artefatos · {len(high)} RISCO ALTO → {OUT/'provenance.md'}", flush=True)
    for r in high:
        print(f"    RISCO ALTO: {r['id']} {r['artifact'].split('::')[-1].strip()} — {r['risk_reasons']}", flush=True)
    return records


if __name__ == "__main__":
    main()
