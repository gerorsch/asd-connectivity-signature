"""GATE de subtipagem ASD (F1) — decide GO/STOP barato antes da pipeline completa.

Clusteriza a FC ComBat-harmonizada dos ASD (k=2..6) e mede, por k:
  - assoc SITE (AMI cluster×site): ALTO = clusters são site (ruim);
  - assoc CLÍNICA (Kruskal-Wallis cluster×ADOS total/social/RRB + permutação): SIG = clusters são clínicos (bom);
  - ESTABILIDADE (2-metades → prediz full → ARI, R rep): ALTO = partição reproduzível;
  - confounds (AMI cluster×sexo; KW cluster×idade/FD).
GO se algum k: AMI-site baixo + ADOS-p<0.05 + ARI≳0.5. STOP senão (negativo honesto: FC-ASD sem subtipos resolvíveis).

  python -m sigma.experiments.run_subtype_gate --atlas cc200
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd
from scipy.stats import kruskal
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from sigma import config
from sigma.experiments.braingnn_data import build_connectomes
from sigma.experiments.roiseries import load_roiseries

from tools.harmonization import combat_fit, combat_transform

_ROIS = {"cc200": ("rois_cc200", "_rois_cc200.1D"), "cc400": ("rois_cc400", "_rois_cc400.1D")}


def _kw(labels, val):
    """Kruskal-Wallis de `val` entre clusters (só não-NaN) + permutação. Retorna (p, p_perm, n, means)."""
    m = ~np.isnan(val)
    lab, v = labels[m], val[m]
    groups = [v[lab == c] for c in np.unique(lab) if (lab == c).sum() >= 3]
    if len(groups) < 2:
        return np.nan, np.nan, m.sum(), {}
    H = kruskal(*groups).statistic
    rng = np.random.default_rng(0); null = []
    for _ in range(2000):
        p = rng.permutation(lab)
        g = [v[p == c] for c in np.unique(p) if (p == c).sum() >= 3]
        null.append(kruskal(*g).statistic if len(g) >= 2 else 0)
    p_perm = float((np.array(null) >= H).mean())
    means = {int(c): float(np.nanmean(v[lab == c])) for c in np.unique(lab)}
    return float(kruskal(*groups).pvalue), p_perm, int(m.sum()), means


def _stability(Z, k, R=20, seed=0):
    """2-metades: k-means em cada metade, prediz FULL, ARI entre as 2 predições. Média sobre R."""
    rng = np.random.default_rng(seed); n = len(Z); aris = []
    for _ in range(R):
        idx = rng.permutation(n); h1, h2 = idx[: n // 2], idx[n // 2:]
        m1 = KMeans(k, n_init=5, random_state=0).fit(Z[h1])
        m2 = KMeans(k, n_init=5, random_state=0).fit(Z[h2])
        aris.append(adjusted_rand_score(m1.predict(Z), m2.predict(Z)))
    return float(np.mean(aris))


def main(atlas="cc200", strategy="filt_global", ncomp=50, mode="raw"):
    sub, suffix = _ROIS[atlas]
    pheno_path = str(config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv")
    data = load_roiseries(str(config.DATA_ROOT / "ABIDE_I" / "cpac" / strategy / sub), pheno_path,
                          suffix, fd_thresh=config.FD_THRESH)
    y, sites, fids, age, fd = data["y"], data["sites"], data["fids"], data["age"], data["fd"]
    fc, _ = build_connectomes(data["ts"], tag=f"{atlas}_{strategy}")
    iu = np.triu_indices(fc.shape[1], k=1)
    FC = np.nan_to_num(fc[:, iu[0], iu[1]])
    sex = data["sex"]
    a = np.where(y == 1)[0]; td = np.where(y == 0)[0]
    sites_a, fids_a, age_a, fd_a, sex_a = sites[a], [fids[i] for i in a], age[a], fd[a], sex[a]
    FC_all = FC                                          # todos (TD+ASD) p/ ComBat/normativo
    # clínica (ADOS) por fid
    ph = pd.read_csv(pheno_path).set_index("FILE_ID")
    def col(name):
        v = np.array([pd.to_numeric(ph.loc[f, name], errors="coerce") if f in ph.index else np.nan
                      for f in fids_a], float)
        v[v <= -1000] = np.nan; return v
    ados_t, ados_s, ados_r = col("ADOS_TOTAL"), col("ADOS_SOCIAL"), col("ADOS_STEREO_BEHAV")
    print(f"[gate] {len(a)} ASD · ADOS_total n={np.isfinite(ados_t).sum()} social n={np.isfinite(ados_s).sum()} "
          f"RRB n={np.isfinite(ados_r).sum()} · {len(set(sites_a))} sites", flush=True)

    # ComBat remove site de TODOS. raw=FC-ASD harmonizada; normative=DESVIO da norma TD (isola ASD-específico)
    par = combat_fit(FC_all, np.asarray(sites)); FCh = combat_transform(FC_all, np.asarray(sites), par)
    if mode == "normative":
        az = (age - np.nanmean(age)) / (np.nanstd(age) + 1e-8)
        D = np.column_stack([np.ones(len(y)), np.nan_to_num(az), (sex == 2).astype(float)])
        B = np.linalg.lstsq(D[td], FCh[td], rcond=None)[0]          # norma TD por aresta ~ idade+sexo
        rstd = (FCh[td] - D[td] @ B).std(0) + 1e-6
        Xc = (FCh[a] - D[a] @ B) / rstd                            # z-desvio de cada ASD vs norma TD
    else:
        Xc = FCh[a]
    Z = PCA(ncomp, random_state=0).fit_transform(StandardScaler().fit_transform(Xc))
    sites_i = pd.factorize(sites_a)[0]
    print(f"[mode={mode}] matriz de clustering Xc{Xc.shape}", flush=True)

    print(f"\n{'k':>2} {'AMI-site':>9} {'ARI-estab':>10} {'ADOStot-p':>10} {'ADOSsoc-p':>10} {'ADOSrrb-p':>10} "
          f"{'AMI-sexo':>9} {'idade-p':>9}", flush=True)
    print("-" * 82)
    for k in range(2, 7):
        lab = KMeans(k, n_init=10, random_state=0).fit_predict(Z)
        ami_site = adjusted_mutual_info_score(lab, sites_i)
        stab = _stability(Z, k)
        pt, ptp, _, mt = _kw(lab, ados_t)
        ps, psp, _, ms = _kw(lab, ados_s)
        pr, prp, _, mr = _kw(lab, ados_r)
        ami_sex = adjusted_mutual_info_score(lab, sex_a)
        pa, _, _, _ = _kw(lab, age_a)
        flag = "  <-- GO?" if (ami_site < 0.1 and min(ptp, psp, prp) < 0.05 and stab > 0.5) else ""
        print(f"{k:>2} {ami_site:>9.3f} {stab:>10.3f} {ptp:>10.3f} {psp:>10.3f} {prp:>10.3f} "
              f"{ami_sex:>9.3f} {pa:>9.3f}{flag}", flush=True)
        if k in (2, 3):                                  # perfil social-vs-RRB dos clusters (o achado-ouro)
            print(f"     social/RRB por cluster: soc={ [round(v,1) for v in ms.values()] } "
                  f"rrb={ [round(v,1) for v in mr.values()] }", flush=True)
    print(f"\nGATE: GO se algum k tem AMI-site<0.1 + algum ADOS-p<0.05 + ARI-estab>0.5. Senão STOP (negativo honesto).",
          flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", choices=list(_ROIS), default="cc200")
    ap.add_argument("--strategy", default="filt_global")
    ap.add_argument("--ncomp", type=int, default=50)
    ap.add_argument("--mode", choices=["raw", "normative"], default="raw")
    t0 = time.time()
    main(**vars(ap.parse_args()))
    print(f"\n[done] {time.time()-t0:.0f}s", flush=True)
