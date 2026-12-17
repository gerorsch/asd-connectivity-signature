"""Gera o artefato que FALTAVA: correlações r(FD, conectividade média por par) em nível de sujeito.
Antes, esses 7 números só existiam hardcoded na fig_C. Agora vêm de um artefato reproduzível.

Saída: sigma/outputs/motion_fd_correlations.json (36 pares + t, p; marca os 7 canônicos).
Rodar: python -m sigma.experiments.compute_motion_correlations
"""
from __future__ import annotations

import json

import numpy as np
from scipy import stats

from sigma import config
from sigma.experiments.sevenpair_data import PAIRS, SevenPairFeatureTools
from sigma.experiments.feature_pipeline import YEO7

OUT = config.OUTPUTS / "motion_fd_correlations.json"


def main(atlas="cc200", strategy="filt_global"):
    feats = SevenPairFeatureTools(atlas, strategy).load()
    X = feats.features_36()
    fd = feats.fd
    N = len(fd)
    can = set(feats.canonical7()["indices"])
    pairs = []
    for i, (a, b) in enumerate(PAIRS):
        rv = float(np.corrcoef(fd, X[:, i])[0, 1])
        # t e p da correlação (df = N-2)
        tv = rv * np.sqrt((N - 2) / max(1e-12, 1 - rv ** 2))
        pv = float(2 * stats.t.sf(abs(tv), df=N - 2))
        pairs.append(dict(net_a=YEO7[a], net_b=YEO7[b], r=round(rv, 6),
                          t=round(float(tv), 4), p=pv, canonical=bool(i in can)))
    out = dict(atlas=atlas, strategy=strategy, N=int(N),
               method="subject-level Pearson r(mean FD, mean pair connectivity)",
               source_loader="sigma.experiments.roiseries.load_roiseries + QC",
               pairs=pairs)
    OUT.write_text(json.dumps(out, indent=2))
    print(f"[motion-corr] N={N} · 36 pares · salvo em {OUT}", flush=True)
    for p in pairs:
        if p["canonical"]:
            print(f"    {p['net_a']} x {p['net_b']}: r={p['r']:+.3f} (p={p['p']:.1e})", flush=True)
    return out


if __name__ == "__main__":
    main()
