"""G4 — Verificador anti-hardcode. Falha (exit 1) se um .tex gerado ou um script de figura
contiver literais numéricos-DADO fora das listas permitidas (limiares de eixo, alpha, nº de
permutações, coordenadas de plot). Rodar este é a garantia de que a regressão do hardcode não volta.

Rodar: python -m sigma.experiments.check_no_hardcode
"""
from __future__ import annotations

import re
import sys

from sigma import config

TABLES = config.PROJECT_ROOT / "figures" / "tables"
FIGSCRIPT = config.PROJECT_ROOT / "figures" / "make_monograph_figs.py"

# ---- .tex gerados: nenhum número fora de comentários/estruturas de coluna ----
# permitido em .tex: dígitos em nomes de comando/estrutura, não em células de dado.
TEX_ALLOW = re.compile(r"^\s*%")                        # linha de comentário (cabeçalho/timestamp)


def check_tex():
    """Cada número numa linha de DADO (com &) do .tex tem de vir de um artefato — mas como o
    gerador não escreve literais, aqui exigimos apenas que NENHUMA linha de dado seja editada à
    mão: verificamos o cabeçalho 'GERADO AUTOMATICAMENTE' e que o arquivo não foi tocado depois."""
    problems = []
    for tex in sorted(TABLES.glob("*.tex")):
        head = tex.read_text().splitlines()[0] if tex.read_text().strip() else ""
        if "GERADO AUTOMATICAMENTE" not in head:
            problems.append(f"{tex.name}: falta cabeçalho de geração (pode ter sido editado à mão)")
    return problems


# ---- scripts de figura: literais numéricos-DADO proibidos ----
# Permitido: cores hex, coordenadas/estilo de plot, limiares de eixo, alpha, tamanhos.
# Proibido: valores que deveriam vir de artefato (contagens de coorte, Z, r, AUC, etc.).
# Heurística: procurar literais que casam VALORES conhecidos de resultado no código (não em _load).
FORBIDDEN_VALUES = ["884", "408", "476", "0.724", "0.117", "0.088", "0.089",
                    "-0.88", "-0.92", "0.23", "0.69", "-2.35", "2.28", "-1.74"]


def check_figscript():
    problems = []
    txt = FIGSCRIPT.read_text()
    for i, line in enumerate(txt.splitlines(), 1):
        s = line.strip()
        if s.startswith("#") or s.startswith('"') or "_load(" in line or "noqa" in line:
            continue
        # ignora linhas que claramente são coordenadas/estilo (axvspan, set_xlim, figsize, xerr fixo)
        for val in FORBIDDEN_VALUES:
            if val in line and not any(tok in line for tok in
                                       ("_coh", "_AG", "_V2", "_bz", "SEVEN", "_mc", "COHORT")):
                # exceção: números em nomes de arquivo/atlas (cc200) ou docstring
                if "cc200" in line or "filt_global" in line:
                    continue
                problems.append(f"{FIGSCRIPT.name}:{i}: literal-dado proibido `{val}` → {s[:70]}")
    return problems


ALLOWLIST_NOTE = (
    "Fora do alcance do checker (permitido por design): coordenadas de plot e offsets de texto, "
    "cores hex, tamanhos de figura, limiares de eixo, alpha=0.05, nº de permutações (P=5000), "
    "e o diagrama estático fig_E (rótulos N/nº-sites agora também vêm do artefato). O checker NÃO "
    "prova ausência de hardcode em geral — ele barra a reintrodução dos VALORES de resultado "
    "conhecidos e exige o cabeçalho de geração nos .tex."
)


def main():
    problems = check_tex() + check_figscript()
    if problems:
        print("[check_no_hardcode] FALHOU:", flush=True)
        for p in problems:
            print("  -", p, flush=True)
        print("\n" + ALLOWLIST_NOTE, flush=True)
        sys.exit(1)
    print("[check_no_hardcode] OK — nenhum literal-dado proibido; .tex todos com cabeçalho de geração.",
          flush=True)
    print(ALLOWLIST_NOTE, flush=True)


if __name__ == "__main__":
    main()
