"""Teste do mapeamento Yeo derivado por sobreposição (cc400 → Yeo-17)."""
from __future__ import annotations

import numpy as np
import pytest

from sigma._reuse import ensure_reuse_on_path
ensure_reuse_on_path()
from tools.atlas_coords import build_yeo_for_atlas  # noqa: E402


@pytest.mark.slow
def test_cc400_yeo_mapping():
    yeo = build_yeo_for_atlas("cc400", n_networks=17)
    assert yeo.shape == (392,)                       # mesma ordem das colunas .1D
    assert yeo.min() >= 0 and yeo.max() <= 17        # 0=sem rede; 1..17 redes Yeo
    assert (yeo > 0).mean() > 0.7                    # maioria das ROIs em alguma rede cortical
    assert len(set(yeo[yeo > 0].tolist())) >= 15     # quase todas as 17 redes representadas
