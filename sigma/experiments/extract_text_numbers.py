"""T2 — Extrai os números escritos nos .tex do TCC. Emite sigma/outputs/audit/text_numbers.csv:
arquivo, linha, secao, token, valor, contexto. Filtra anos, refs, cite/label, e não-empíricos.

Rodar: python -m sigma.experiments.extract_text_numbers [--tex-dir <dir>]
"""
from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

from sigma import config

OUT = config.OUTPUTS / "audit"
DEFAULT_TEX = config.TCC_ROOT / "overleaf_tcc"

NUM = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?(?:\s*\\times\s*10\^\{?-?\d+\}?)?(?:e-?\d+)?")
# comandos onde números NÃO são afirmações empíricas
SKIP_CMD = re.compile(r"\\(cite|ref|eqref|label|includegraphics|input|include|url|autoref|pageref)\s*\{[^}]*\}")
SECT = re.compile(r"\\(sub)*section\*?\{([^}]*)\}")


def _clean_line(line: str) -> str:
    line = SKIP_CMD.sub(" ", line)                 # remove refs/cites/labels
    line = re.sub(r"width=[\d.]+\\?\w*", " ", line)  # tamanhos de figura
    return line


def _is_year(tok: str) -> bool:
    tok2 = tok.replace(",", "")
    try:
        v = float(tok2)
        return 1900 <= v <= 2030 and "." not in tok2
    except ValueError:
        return False


def extract(tex_dir: Path):
    files = sorted(tex_dir.glob("chapters/*.tex")) + [tex_dir / "secoes" / "abstract.tex"]
    rows = []
    for f in files:
        if not f.exists():
            continue
        section = ""
        for i, raw in enumerate(f.read_text(errors="ignore").splitlines(), 1):
            ms = SECT.search(raw)
            if ms:
                section = ms.group(2)
            if raw.lstrip().startswith("%"):        # comentário inteiro
                continue
            line = _clean_line(raw)
            for m in NUM.finditer(line):
                tok = m.group().strip()
                if _is_year(tok):
                    continue
                if tok in ("-", "+") or re.fullmatch(r"[-+]?0+", tok.replace(",", "")):
                    pass  # mantém zeros explícitos (ex.: 0.000)
                # ignora numeração de item/coluna trivial de 1 dígito isolada sem ponto e sem sinal?
                # mantemos tudo com ponto decimal ou >=2 dígitos ou sinal (afirmações empíricas).
                digits = tok.replace(",", "").replace("+", "").replace("-", "")
                if "." not in tok and "times" not in tok and "e" not in tok and len(digits) < 2:
                    continue
                start = max(0, m.start() - 40)
                ctx = line[start:m.end() + 40].replace("\n", " ").strip()
                rows.append(dict(file=f.name, line=i, section=section, token=tok,
                                 value=_to_float(tok), context=ctx))
    return rows


def _to_float(tok: str):
    s = tok.replace(",", "").replace(" ", "")
    mt = re.match(r"([-+]?\d+(?:\.\d+)?)\\times10\^\{?(-?\d+)\}?", s)
    if mt:
        return float(mt.group(1)) * 10 ** int(mt.group(2))
    me = re.match(r"([-+]?\d+(?:\.\d+)?)e(-?\d+)", s)
    if me:
        return float(me.group(1)) * 10 ** int(me.group(2))
    try:
        return float(s)
    except ValueError:
        return None


def main(tex_dir=None):
    tex_dir = Path(tex_dir) if tex_dir else DEFAULT_TEX
    OUT.mkdir(parents=True, exist_ok=True)
    rows = extract(tex_dir)
    with open(OUT / "text_numbers.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["file", "line", "section", "token", "value", "context"])
        w.writeheader()
        w.writerows(rows)
    print(f"[T2] {len(rows)} números empíricos extraídos → {OUT/'text_numbers.csv'}", flush=True)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tex-dir", default=None)
    main(**vars(ap.parse_args()))
