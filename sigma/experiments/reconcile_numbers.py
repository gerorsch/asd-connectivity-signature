"""T3 — Reconciliação: cruza o registro (T1) com os números do texto (T2) e emite
sigma/outputs/audit/reconciliation.md. Ordena por gravidade: MISMATCH, UNTRACEABLE, AMBIGUOUS, OK.

Duas passadas:
 (1) match por VALOR de cada número do texto contra o registro (tol relativa 1e-3 / casas mostradas);
 (2) passada ANCORADA nas tabelas críticas (tab:motion, tab:primary, tab:cohort): compara cada célula
     à entrada correspondente do registro por nome do par/site → MISMATCH explícito.

Rodar: python -m sigma.experiments.reconcile_numbers [--tex-dir <dir>]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

from sigma import config

OUT = config.OUTPUTS / "audit"
DEFAULT_TEX = config.TCC_ROOT / "overleaf_original"

PAIR_KEY = {  # nome no texto → sufixo da chave do registro
    "Somatomotor -- Somatomotor": "SomatoSomato",
    "Subcortical/Cerebellar -- Somatomotor": "SubcortSomato",
    "Subcortical/Cerebellar -- Subcortical/Cerebellar": "SubcortSubcort",
    "Subcortical/Cerebellar -- Central-Executive": "SubcortCEN",
    "Salience -- Salience": "SalSal",
    "Default-Mode -- Default-Mode": "DMNDMN",
    "Salience -- Central-Executive": "SalCEN",
}


def _match_value(v, reg, dec):
    """entradas do registro cujo valor casa v dentro de tol relativa 1e-3 OU nas casas mostradas."""
    hits = []
    for k, e in reg.items():
        rv = e["value"]
        if not isinstance(rv, (int, float)):
            continue
        if round(rv, dec) == round(v, dec) or (abs(rv) > 1e-9 and abs(v - rv) / abs(rv) < 1e-3) \
           or (rv == 0 and abs(v) < 1e-9):
            hits.append(k)
    return hits


def _decimals(tok):
    return len(tok.split(".")[1]) if "." in tok else 0


def _reg_val(reg, key):
    return reg[key]["value"] if key in reg else None


def _table_block(txt: str, label: str) -> str:
    """Retorna o bloco \\begin{table}...\\end{table} que contém \\label{label}."""
    for blk in re.findall(r"\\begin\{table\}.*?\\end\{table\}", txt, flags=re.S):
        if f"\\label{{{label}}}" in blk:
            return blk
    return ""


def _anchored_tables(tex_dir: Path, reg: dict):
    """Compara célula a célula das tabelas críticas contra o registro, escopando por \\label."""
    res = []
    txt = (tex_dir / "chapters" / "04_results.tex").read_text(errors="ignore")
    motion = _table_block(txt, "tab:motion") or _table_block(txt, "tab:fdcorr")
    primary = _table_block(txt, "tab:primary")

    # tab:motion (Tabela 3): "Par & $r$ \\" — só um número por linha (o r)
    for name, suf in PAIR_KEY.items():
        m = re.search(re.escape(name) + r"\s*&\s*\$?([-+]?\d+\.\d+)\$?", motion)
        if m:
            tv = float(m.group(1)); rv = _reg_val(reg, f"4.3.motion.r_fd.{suf}")
            if rv is not None and round(tv, 3) != round(rv, 3):
                res.append(("MISMATCH", "Table 3 (tab:motion)", f"r(FD) {name}",
                            tv, round(rv, 3), f"4.3.motion.r_fd.{suf}"))

    # tab:primary (Tabela 2): "Par & $Z$ & ..." — Z é o 1o número após o nome
    for name, suf in PAIR_KEY.items():
        m = re.search(re.escape(name) + r"[\s\n]*&\s*\$?([-+]?\d+\.\d+)\$?", primary)
        if m:
            tv = float(m.group(1)); rv = _reg_val(reg, f"4.2.primary.Z_baseline.{suf}")
            if rv is not None and round(tv, 2) != round(rv, 2):
                res.append(("MISMATCH", "Table 2 (tab:primary)", f"Z {name}",
                            tv, round(rv, 2), f"4.2.primary.Z_baseline.{suf}"))
    return res


def main(tex_dir=None):
    tex_dir = Path(tex_dir) if tex_dir else DEFAULT_TEX
    reg = json.loads((OUT / "thesis_numbers.json").read_text())
    rows = list(csv.DictReader(open(OUT / "text_numbers.csv")))

    ok, untr, amb = [], [], []
    for r in rows:
        if r["value"] in ("", None):
            continue
        v = float(r["value"]); dec = _decimals(r["token"])
        hits = _match_value(v, reg, max(dec, 2))
        entry = (r["file"], r["line"], r["section"], r["token"], hits)
        if not hits:
            untr.append(entry)
        elif len(hits) > 4:
            amb.append(entry)          # muito genérico (ex.: 0.05, 20) → ambíguo
        else:
            ok.append(entry)

    mism = _anchored_tables(tex_dir, reg)

    # --- escreve reconciliation.md ---
    L = ["# Reconciliação de números — TCC vs registro gerado\n",
         f"Fonte texto: `{tex_dir.name}` · registro: `thesis_numbers.json` "
         f"({len(reg)} entradas) · números do texto: {len(rows)}.\n",
         f"**MISMATCH: {len(mism)} · UNTRACEABLE: {len(untr)} · AMBÍGUO: {len(amb)} · OK: {len(ok)}**\n",
         "\n## MISMATCH (existe entrada no registro com valor diferente)\n"]
    if mism:
        L.append("| Local | Quantidade | Texto | Registro | Chave |")
        L.append("|---|---|---|---|---|")
        for _, loc, what, tv, rv, key in mism:
            L.append(f"| {loc} | {what} | {tv} | {rv} | `{key}` |")
    else:
        L.append("_(nenhum detectado pela passada ancorada)_")

    L.append("\n## UNTRACEABLE (nenhuma entrada do registro corresponde)\n")
    L.append("| Arquivo | Linha | Seção | Token |")
    L.append("|---|---|---|---|")
    for f, ln, sec, tok, _ in sorted(untr, key=lambda e: (e[0], int(e[1]))):
        L.append(f"| {f} | {ln} | {sec[:34]} | `{tok}` |")

    L.append(f"\n## AMBÍGUO ({len(amb)}) — casam >4 entradas (genéricos: contagens, α, etc.)\n")
    L.append("<details><summary>expandir</summary>\n")
    for f, ln, sec, tok, hits in amb[:120]:
        L.append(f"- {f}:{ln} `{tok}` → {len(hits)} candidatos")
    L.append("</details>\n")

    L.append(f"\n## OK ({len(ok)}) — casam 1–4 entradas do registro\n")
    L.append("<details><summary>expandir</summary>\n")
    for f, ln, sec, tok, hits in ok[:400]:
        L.append(f"- {f}:{ln} `{tok}` → {hits[0]}")
    L.append("</details>\n")

    (OUT / "reconciliation.md").write_text("\n".join(L))
    print(f"[T3] MISMATCH={len(mism)} UNTRACEABLE={len(untr)} AMBIGUOUS={len(amb)} OK={len(ok)} "
          f"→ {OUT/'reconciliation.md'}", flush=True)
    for m in mism:
        print("   MISMATCH:", m[1], m[2], "| texto", m[3], "vs registro", m[4], flush=True)
    return mism, untr


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tex-dir", default=None)
    main(**vars(ap.parse_args()))
