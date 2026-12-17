"""PR-04 — testes do perfilamento site×dx e do critério do GATE 1.

Usa famílias sintéticas com propriedade conhecida: uma que SÓ codifica site (deve dar site-AUC alto,
dx-AUC ~chance) e outra que SÓ codifica diagnóstico sem site (dx-AUC alto, site-AUC baixo).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from sigma.eval.profiling import ProfileTools, gate1_decision


def _make(seed=0, n_per=20, n_sites=4):
    rng = np.random.default_rng(seed)
    S = n_per * n_sites
    sites = np.array([f"S{i // n_per}" for i in range(S)])
    y = rng.integers(0, 2, size=S)
    site_code = np.array([int(s[1:]) for s in sites])
    # família SITE: feature = código do site + ruído → prevê site, não diagnóstico
    X_site = (site_code[:, None] + 0.3 * rng.standard_normal((S, 4))).astype(np.float32)
    # família DX: feature = rótulo deslocado + ruído → prevê diagnóstico, ortogonal ao site
    X_dx = (y[:, None] * 2.0 + 0.3 * rng.standard_normal((S, 4))).astype(np.float32)
    return X_site, X_dx, y, sites


def test_site_family_leaks_site():
    X_site, X_dx, y, sites = _make()
    pt = ProfileTools(n_splits=4, seed=0)
    assert pt.site_auc(X_site, sites) > 0.9          # vaza site
    assert pt.loso_dx_auc(X_site, y, sites) < 0.65   # não prevê diagnóstico


def test_dx_family_invariant_and_diagnostic():
    X_site, X_dx, y, sites = _make()
    pt = ProfileTools(n_splits=4, seed=0)
    assert pt.loso_dx_auc(X_dx, y, sites) > 0.9       # prevê diagnóstico sob LOSO
    assert pt.site_auc(X_dx, sites) < 0.7             # pouco viés de site


def test_profile_table_and_determinism():
    X_site, X_dx, y, sites = _make()
    pt = ProfileTools(n_splits=4, seed=0)
    fams = {"AMPLITUDE": X_site, "FORMA": X_dx, "FC": X_site}
    a = pt.profile(fams, y, sites)
    b = pt.profile(fams, y, sites)
    assert list(a.columns) == ["site_auc", "loso_dx_auc"]
    pd.testing.assert_frame_equal(a, b)               # determinístico


def test_gate1_go_and_stop():
    # FORMA bate a FC em dx e tem menos site → GO
    prof = pd.DataFrame({
        "site_auc": [0.95, 0.60, 0.95],
        "loso_dx_auc": [0.55, 0.72, 0.70],
    }, index=["AMPLITUDE", "FORMA", "FC"])
    dec = gate1_decision(prof, fc_name="FC")
    assert dec.go and "FORMA" in dec.winners

    # nenhuma família invariante+diagnóstica → STOP
    prof2 = pd.DataFrame({
        "site_auc": [0.95, 0.94, 0.95],
        "loso_dx_auc": [0.55, 0.60, 0.70],
    }, index=["AMPLITUDE", "FORMA", "FC"])
    assert not gate1_decision(prof2, fc_name="FC").go
