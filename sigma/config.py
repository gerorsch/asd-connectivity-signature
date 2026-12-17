"""Configuração central do MOSAIC GeoScaffold (PR-00): seeds, paths, escala e determinismo.

Princípio (não-negociável): sinal só no NÓ (features per-sujeito), estrutura só na ARESTA
(geometria MNI + Yeo, idêntica entre sujeitos → vazamento de site = 0).
"""
from __future__ import annotations

import os
from pathlib import Path

from sigma._reuse import ensure_reuse_on_path

# ── Reprodutibilidade ────────────────────────────────────────────────────────
SEED = 42
SEEDS = [42, 1337, 2025, 7, 99]   # repetições por fold (mesma disciplina do MOSAIC)

# ── Paths ────────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[1]
TCC_ROOT = REPO_ROOT                            # kept for backwards compatibility
ASD_LOSO_ROOT = REPO_ROOT                       # tools/ (LOSO, stats, store, seed)
DATA_ROOT = Path(os.getenv("ABIDE_DATA_ROOT", REPO_ROOT / "data"))   # ABIDE I derivatives
PROJECT_ROOT = REPO_ROOT / "sigma"
OUTPUTS = PROJECT_ROOT / "outputs"
STORE = OUTPUTS / "predictions.csv"             # store de predições por sujeito (formato MOSAIC)

# ── Escala / atlas ───────────────────────────────────────────────────────────
ATLAS = "schaefer400"            # Schaefer-400 parcels
N_PARCELS = 400
YEO_N = 17                       # redes Yeo-17 (membership das arestas same-Yeo)

# ── QC / pré-processamento ───────────────────────────────────────────────────
FD_THRESH = 0.2                  # descartar sujeitos com mean FD >= 0.2 (PR-01)
DENOISE_PRIMARY = "nofilt_noglobal"   # estratégia primária; GSR vira eixo de sweep (PR-10)


def setup_determinism(seed: int = SEED) -> None:
    """Seed global + algoritmos determinísticos (reusa tools.seed.setup_seed do MOSAIC)."""
    ensure_reuse_on_path()
    from tools.seed import setup_seed
    setup_seed(seed, deterministic=True)
