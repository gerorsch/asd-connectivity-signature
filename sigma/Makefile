# Regeneração determinística de tabelas e figuras do TCC a partir dos ARTEFATOS do pipeline.
# Elimina hardcode: nenhum valor numérico é digitado à mão no .tex ou nos scripts de figura.
#
#   make figures-tables   # regenera os 2 artefatos derivados + 4 tabelas + figuras A-E + verifica
#   make check            # só o verificador anti-hardcode + diff de regeneração
#
# Os módulos resolvem a partir da raiz do repositório (por isso o `cd ..`).

RUN = cd .. && python

.PHONY: figures-tables artifacts tables figures check

# artefatos derivados que faltavam (correlações FD; concordância GNN-linear)
artifacts:
	$(RUN) -m sigma.experiments.compute_motion_correlations
	$(RUN) -m sigma.experiments.compute_gnn_linear_agreement

tables: artifacts
	$(RUN) -m sigma.figures.make_tables

figures: artifacts
	$(RUN) sigma/figures/make_monograph_figs.py

check:
	$(RUN) -m sigma.experiments.check_no_hardcode

figures-tables: tables figures check
	@echo "OK: tabelas (sigma/figures/tables/*.tex) e figuras (sigma/outputs/fig_*.pdf) dos artefatos."
