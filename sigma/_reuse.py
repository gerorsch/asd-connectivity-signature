"""Ponte de reuso do MOSAIC existente (asd-loso): LOSO splitter, estatística (Nadeau-Bengio,
DeLong, BH-FDR), store de predições e seed determinístico — NÃO reescrever (PR-00).

Os módulos vivem em `tools/`, instalados como pacote `tools` no venv. Se não estiverem
no path (ex.: rodando de outro venv), inserimos o diretório do asd-loso em sys.path.
"""
from __future__ import annotations

import sys
from pathlib import Path

ASD_LOSO_ROOT = Path(__file__).resolve().parents[1]  # repo root (contains tools/)


def ensure_reuse_on_path() -> None:
    try:
        import tools  # noqa: F401
    except ModuleNotFoundError:
        if str(ASD_LOSO_ROOT) not in sys.path:
            sys.path.insert(0, str(ASD_LOSO_ROOT))
        import tools  # noqa: F401  (re-tenta; erro real propaga)
