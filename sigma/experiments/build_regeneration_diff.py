"""G3 — Teste de regressão: compara as tabelas REGENERADAS (dos artefatos) com as PUBLICADAS
(TCC original) e classifica cada diferença como ESPERADA (corrige erro conhecido / ruído de
permutação / arredondamento central) ou INESPERADA (bug novo → investigar).

Saída: sigma/outputs/audit/regeneration_diff.md
Rodar: python -m sigma.experiments.build_regeneration_diff [--orig <dir>]
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

from sigma import config

OUT = config.OUTPUTS / "audit"
GEN = config.PROJECT_ROOT / "figures" / "tables"
DEFAULT_ORIG = config.TCC_ROOT / "overleaf_original"

# diferenças ESPERADAS conhecidas (da errata consolidada)
EXPECTED = {
    "tab:cohort": "Tabela 1 inteira regenerada da coorte real (linhas por site, GU→UM_2, "
                  "USM 0→23 TD, FD-total 0.078→0.082). Errata §B/D.",
    "tab:fdcorr": "Tabela 3: 4 de 7 células corrigidas (Subcort×Subcort, Subcort×CEN, Sal×Sal, "
                  "Sal×CEN +0.117). Errata §A/B.",
    "tab:primary": "Tabela 2: Z do DMN −0.88→−0.92 (baseline). p/q de pares no piso podem variar "
                   "por ruído de permutação (re-execução) e por arredondamento central. Errata §C.",
    "tab:gnn_summary": "Tabela 4: valores conferiam; mudanças só de precisão/formatação central.",
}


def _num(s):
    s = s.replace("$", "").replace("\\", "").replace(",", "").replace("+", "").replace(" ", "").strip()
    # notação "times10^{-4}" ou "e-4" (com o '-' possivelmente entre cifrões no original)
    mt = re.search(r"([-+]?\d+(?:\.\d+)?)(?:times10\^?\{?|e)(-?\d+)\}?", s)
    if mt:
        return float(mt.group(1)) * 10 ** int(mt.group(2))
    m = re.search(r"[-+]?\d+(?:\.\d+)?", s)
    if not m:
        return None
    try:
        return float(m.group())
    except ValueError:
        return None


def _rows(block):
    """{primeira-celula-texto: [valores numéricos das demais células]} para linhas de dados.
    Junta linhas lógicas por '\\\\' (o nome do par e os valores podem estar em linhas físicas
    separadas no .tex original)."""
    # isola o corpo do tabular e remove comentários
    m = re.search(r"\\begin\{tabular\}.*?\\end\{tabular\}", block, flags=re.S)
    body = m.group() if m else block
    body = "\n".join(ln for ln in body.splitlines() if not ln.strip().startswith("%"))
    out = {}
    for chunk in body.split("\\\\"):
        chunk = re.sub(r"\\(top|mid|bottom)rule", " ", chunk)
        if "&" not in chunk:
            continue
        cells = [c.strip() for c in chunk.split("&")]
        key = re.sub(r"[^A-Za-z/]", "", cells[0].replace("--", " ")).lower()[:26]
        vals = [_num(c) for c in cells[1:]]
        if key and any(v is not None for v in vals):
            out[key] = vals
    return out


def _block(txt, label):
    for blk in re.findall(r"\\begin\{table\}.*?\\end\{table\}", txt, flags=re.S):
        if f"\\label{{{label}}}" in blk:
            return blk
    return ""


def main(orig=None):
    orig = Path(orig) if orig else DEFAULT_ORIG
    otxt = (orig / "chapters" / "04_results.tex").read_text()
    gen = {"tab:cohort": (GEN / "tab_cohort.tex").read_text(),
           "tab:primary": (GEN / "tab_primary.tex").read_text(),
           "tab:motion→fdcorr": (GEN / "tab_motion.tex").read_text(),
           "tab:gnn_summary": (GEN / "tab_gnn_summary.tex").read_text()}
    orig_labels = {"tab:cohort": "tab:cohort", "tab:primary": "tab:primary",
                   "tab:motion→fdcorr": "tab:motion", "tab:gnn_summary": "tab:gnn_summary"}

    L = ["# G3 — Diff de regeneração (gerado vs TCC publicado)\n",
         "Cada diferença: ESPERADA (corrige erro conhecido / ruído de permutação / arredondamento) "
         "ou INESPERADA (bug novo). Fonte publicada: `overleaf_original`.\n"]
    n_exp, n_unexp, unexpected = 0, 0, []
    for gkey, gblk in gen.items():
        olabel = orig_labels[gkey]
        genlabel = re.search(r"\\label\{(tab:\w+)\}", gblk).group(1)
        gr = _rows(gblk)
        orr = _rows(_block(otxt, olabel))
        exp_txt = EXPECTED.get(genlabel, EXPECTED.get(olabel, ""))
        L.append(f"\n## {gkey}  →  gerada `{genlabel}`")
        L.append(f"_Esperado_: {exp_txt}\n")
        diffs = []
        keys = set(gr) | set(orr)
        for k in sorted(keys):
            gv, ov = gr.get(k), orr.get(k)
            if gv is None:
                diffs.append(f"- linha `{k}` só na GERADA (nova/renomeada)"); continue
            if ov is None:
                diffs.append(f"- linha `{k}` só na PUBLICADA (removida/renomeada)"); continue
            for i, (a, b) in enumerate(zip(gv, ov)):
                if a is None or b is None:
                    continue
                if abs(a - b) > max(1e-3, 0.01 * abs(b)):
                    # classificação
                    cat = "ESPERADA" if exp_txt else "INESPERADA?"
                    if cat.startswith("INESP"):
                        unexpected.append((genlabel, k, i, b, a)); n_unexp += 1
                    else:
                        n_exp += 1
                    diffs.append(f"- `{k}` col{i+1}: publicado **{b}** → gerado **{a}**  [{cat}]")
        L += diffs or ["- (sem diferenças numéricas materiais)"]

    L.insert(2, f"**ESPERADAS: {n_exp} · INESPERADAS: {n_unexp}**\n")
    if unexpected:
        L.append("\n## ⚠️ INESPERADAS (investigar antes de seguir)\n")
        for lab, k, i, b, a in unexpected:
            L.append(f"- {lab} `{k}` col{i+1}: {b} → {a}")
    (OUT / "regeneration_diff.md").write_text("\n".join(L))
    print(f"[G3] ESPERADAS={n_exp} INESPERADAS={n_unexp} → {OUT/'regeneration_diff.md'}", flush=True)
    for u in unexpected:
        print("   INESPERADA:", u, flush=True)
    return n_exp, n_unexp


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", default=None)
    main(**vars(ap.parse_args()))
