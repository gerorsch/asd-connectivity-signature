# T0 — Proveniência de Tabelas e Figuras


**9/13 artefatos marcados RISCO ALTO.** Causa dominante: tabelas hardcoded no `.tex` e figuras A/B/C/D/E com valores hardcoded em `make_monograph_figs.py` (não lidos dos artefatos do pipeline).

| ID | Tipo | Artefato | Gerador | Loader canônico | Hardcoded | Risco |
|---|---|---|---|---|---|---|
| Table 1 | table | tab:cohort | NENHUM | NÃO | sim | **ALTO** |
| Table 2 | table | tab:primary | NENHUM | NÃO | sim | **ALTO** |
| Table 3 | table | tab:motion | NENHUM | NÃO | sim | **ALTO** |
| Table 4 | table | tab:gnn_summary | NENHUM | NÃO | sim | **ALTO** |
| Fig 1 | figure | fig_E_pipeline.pdf | sigma/figures/make_monograph_figs.py | NÃO | sim | **ALTO** |
| Fig 2 | figure | fig_A_cohort_per_site.pdf | sigma/figures/make_monograph_figs.py | NÃO | sim | **ALTO** |
| Fig 3 | figure | fig_brain_systems.png | sigma/figures/plot_brain_systems.py | sim | não | ok |
| Fig 4 | figure | fig_network_contrast_asd.png | sigma/figures/plot_linear_matrix.py | sim | não | ok |
| Fig 5 | figure | fig_B_seven_pair_effects.pdf | sigma/figures/make_monograph_figs.py | NÃO | sim | **ALTO** |
| Fig 6 | figure | fig_C_fd_correlations.pdf | sigma/figures/make_monograph_figs.py | NÃO | sim | **ALTO** |
| Fig 7 | figure | fig_D_linear_vs_gnn.pdf | sigma/figures/make_monograph_figs.py | NÃO | sim | **ALTO** |
| Fig 8 | figure | fig_45_sevenpair.pdf | sigma/experiments/run_sevenpair_v2.py | sim | não | ok |
| Fig 9 | figure | fig_brain_connectome.png | sigma/figures/plot_brain_connectome.py | sim | não | ok |

## Detalhe dos RISCO ALTO

- **Table 1** (chapters/04_results.tex :: tab:cohort): sem script gerador (a), não usa loader canônico / hardcoded (b). Fonte: hand-typed; deveria vir de cohort_audit.py.
- **Table 2** (chapters/04_results.tex :: tab:primary): sem script gerador (a), não usa loader canônico / hardcoded (b). Fonte: dmn_linear_confirm_cc200_filt_global.json (transcrito à mão).
- **Table 3** (chapters/04_results.tex :: tab:motion): sem script gerador (a), não usa loader canônico / hardcoded (b). Fonte: correlações FD (transcritas à mão; divergem da fig_C e do recompute).
- **Table 4** (chapters/04_results.tex :: tab:gnn_summary): sem script gerador (a), não usa loader canônico / hardcoded (b). Fonte: confirm_structure_cc200_filt_global.json (transcrito à mão).
- **Fig 1** (secoes/fig_E_pipeline.pdf): não usa loader canônico / hardcoded (b). Fonte: diagrama (sem dados).
- **Fig 2** (figuras/fig_A_cohort_per_site.pdf): não usa loader canônico / hardcoded (b). Fonte: valores por site HARDCODED no script (não lê o loader).
- **Fig 5** (figuras/fig_B_seven_pair_effects.pdf): não usa loader canônico / hardcoded (b). Fonte: 7 valores Z HARDCODED no script.
- **Fig 6** (figuras/fig_C_fd_correlations.pdf): não usa loader canônico / hardcoded (b). Fonte: 7 correlações FD HARDCODED no script (corretas, batem o recompute).
- **Fig 7** (figuras/fig_D_linear_vs_gnn.pdf): não usa loader canônico / hardcoded (b). Fonte: métricas GNN-vs-linear HARDCODED no script.