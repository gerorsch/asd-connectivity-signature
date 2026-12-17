"""Resultado PRINCIPAL (determinístico, reproduzível): contraste de rede ASD−TD na FC linear,
com permutação + BH-FDR e controle within-site.

Motivação: a leitura por gates de GNN é NÃO-determinística na GPU (scatter atômico) e instável
entre execuções com poucos seeds. O método linear (Stouffer cross-site por aresta) é determinístico
e site-aware por construção → serve de âncora rigorosa. Estatística por par de rede Yeo:
T_uv = média do Z de Stouffer (t ASD−TD por site, combinado) sobre as arestas do par. Nulo por
permutação de rótulo (global E within-site), BH sobre os 36 pares. Sinal: Z>0 = ASD>TD (hiper).

Rodar: python -m sigma.experiments.run_dmn_linear_confirm --atlas cc200
"""
from __future__ import annotations

import json

import numpy as np
from scipy import stats

from sigma import config
from sigma._reuse import ensure_reuse_on_path
from sigma.experiments.feature_pipeline import YEO7, _motion_residualize, _stability_Z, _vectorize
from sigma.experiments.roiseries import load_roiseries
from sigma.experiments.run_tangent_loso import _features, _ROIS

ensure_reuse_on_path()
from tools.atlas_coords import build_yeo_for_atlas  # noqa: E402
from tools.stats import benjamini_hochberg  # noqa: E402

N_NET = 8


def _stouffer_Z(X, y, sites, allsites, weighted=False):
    """Combinação de Stouffer do t (ASD−TD) por site. weighted=True usa peso √n_site (Stouffer
    ponderado: melhora potência e trata tamanhos de site desiguais); False = pesos iguais (=_stability_Z)."""
    Ts, Ws = [], []
    for s in allsites:
        a = (sites == s) & (y == 1); t = (sites == s) & (y == 0)
        na, nt = int(a.sum()), int(t.sum())
        if na < 3 or nt < 3:
            continue
        tv, _ = stats.ttest_ind(X[a], X[t], axis=0, equal_var=False)
        Ts.append(np.nan_to_num(tv)); Ws.append(np.sqrt(na + nt) if weighted else 1.0)
    Ts = np.asarray(Ts); Ws = np.asarray(Ws)
    return (Ws[:, None] * Ts).sum(0) / np.sqrt((Ws ** 2).sum())


def _net_contrast(Z, ia, ib, n=N_NET):
    """Média SINALIZADA de Z por par de rede (simétrica). ia,ib = rede de cada endpoint da aresta."""
    S = np.zeros(n * n); C = np.zeros(n * n)
    fab = ia * n + ib; fba = ib * n + ia
    np.add.at(S, fab, Z); np.add.at(C, fab, 1.0)
    np.add.at(S, fba, Z); np.add.at(C, fba, 1.0)     # diagonal conta 2×S e 2×C → média intacta
    M = np.divide(S, C, out=np.zeros_like(S), where=C > 0).reshape(n, n)
    return M


def main(atlas="cc200", strategy="filt_global", n_perm=5000, seed=0, motion_rm=False,
         weighted=False, min_site_n=0):
    sub, suffix = _ROIS[atlas]
    d = load_roiseries(str(config.DATA_ROOT / "ABIDE_I" / "cpac" / strategy / sub),
                       str(config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv"),
                       suffix, fd_thresh=config.FD_THRESH)
    y = d["y"].astype(int); sites = d["sites"]
    X = _features(d["ts"], "correlation", f"{atlas}_{strategy}")   # FC vetorizada cacheada
    if min_site_n > 0:                  # sensibilidade: exclui sites com min(n_ASD,n_TD) < min_site_n
        keep_sites = {s for s in set(sites)
                      if min(int(((sites == s) & (y == 1)).sum()),
                             int(((sites == s) & (y == 0)).sum())) >= min_site_n}
        m = np.isin(sites, list(keep_sites))
        X, y, sites = X[m], y[m], sites[m]; d = {**d, "fd": d["fd"][m]}
        print(f"[filtro] min_site_n={min_site_n} → {len(keep_sites)} sites, N={len(y)}", flush=True)
    if motion_rm:                       # controle de movimento: regride FD de cada aresta (grupo todo)
        X = _motion_residualize(X, d["fd"], np.arange(len(y)))
    R = d["ts"][0].shape[1]; iu = np.triu_indices(R, k=1)           # mesma ordem do _features
    yeo = build_yeo_for_atlas(atlas, n_networks=7).astype(int)
    ia, ib = yeo[iu[0]], yeo[iu[1]]
    allsites = sorted(set(sites))
    site_groups = [np.where(sites == s)[0] for s in np.unique(sites)]
    print(f"[setup] N={len(y)} ASD={int(y.sum())} sites={len(allsites)} edges={X.shape[1]} perms={n_perm}",
          flush=True)

    obs = _net_contrast(_stouffer_Z(X, y, sites, allsites, weighted), ia, ib)

    rng = np.random.default_rng(seed)
    n = N_NET; pairs = [(a, b) for a in range(n) for b in range(a, n)]
    idx = np.array([a * n + b for a, b in pairs])
    obs_flat = obs.reshape(-1)[idx]
    null = np.empty((n_perm, len(pairs))); null_ws = np.empty_like(null)
    yp = y.copy(); yq = y.copy()
    for p in range(n_perm):
        rng.shuffle(yp)
        null[p] = _net_contrast(_stouffer_Z(X, yp, sites, allsites, weighted), ia, ib).reshape(-1)[idx]
        for ix in site_groups:
            yq[ix] = rng.permutation(y[ix])
        null_ws[p] = _net_contrast(_stouffer_Z(X, yq, sites, allsites, weighted), ia, ib).reshape(-1)[idx]
    # p-valor de permutação com correção +1 (Phipson & Smyth 2010): p=(1+b)/(P+1) — nunca zero,
    # piso 1/(P+1). b = nº de permutações com |T*| >= |T_obs|.
    pval = (1 + (np.abs(null) >= np.abs(obs_flat)[None]).sum(0)) / (n_perm + 1)
    pval_ws = (1 + (np.abs(null_ws) >= np.abs(obs_flat)[None]).sum(0)) / (n_perm + 1)
    _, q = benjamini_hochberg(pval); _, q_ws = benjamini_hochberg(pval_ws)

    rows = []
    for (a, b), o, pr, qq, prw, qqw in zip(pairs, obs_flat, pval, q, pval_ws, q_ws):
        rows.append(dict(net_a=YEO7[a], net_b=YEO7[b], asd_minus_td_Z=round(float(o), 3),
                         p=round(float(pr), 4), q_bh=round(float(qq), 4), sig=bool(qq < 0.05),
                         p_site=round(float(prw), 4), q_bh_site=round(float(qqw), 4),
                         sig_site=bool(qqw < 0.05)))
    rows.sort(key=lambda r: (r["q_bh"], -abs(r["asd_minus_td_Z"])))

    out = dict(atlas=atlas, strategy=strategy, method="linear_stouffer_perm", n_perm=n_perm,
               N=len(y), motion_rm=motion_rm, weighted=weighted, min_site_n=min_site_n, pairs=rows)
    suf = ("_motionrm" if motion_rm else "") + ("_weighted" if weighted else "") + \
          (f"_minsite{min_site_n}" if min_site_n else "")
    (config.OUTPUTS / f"dmn_linear_confirm_{atlas}_{strategy}{suf}.json").write_text(json.dumps(out, indent=2))

    print("\n=== CONTRASTE DE REDE LINEAR (Stouffer + permutação + BH, determinístico) ===", flush=True)
    print(f"{'par de rede':<34}{'Z(ASD-TD)':>10}{'q(BH)':>8}{'q_site':>8}  sig/site", flush=True)
    for r in rows:
        if r["sig"] or r["sig_site"]:
            nm = f"{r['net_a']} × {r['net_b']}"
            print(f"{nm:<34}{r['asd_minus_td_Z']:>+10.2f}{r['q_bh']:>8.4f}{r['q_bh_site']:>8.4f}"
                  f"  {'✓' if r['sig'] else ' '}/{'✓' if r['sig_site'] else ' '}", flush=True)
    nsig = sum(r["sig"] for r in rows); nboth = sum(r["sig"] and r["sig_site"] for r in rows)
    print(f"\nSignificativos q<0.05 (global): {nsig}/36 · também sob within-site: {nboth}/{nsig}", flush=True)
    print(f"[saved] dmn_linear_confirm_{atlas}_{strategy}.json", flush=True)
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", choices=list(_ROIS), default="cc200")
    ap.add_argument("--strategy", default="filt_global")
    ap.add_argument("--n-perm", dest="n_perm", type=int, default=5000)
    ap.add_argument("--motion-rm", dest="motion_rm", action="store_true")
    ap.add_argument("--weighted", action="store_true", help="Stouffer ponderado por √n_site")
    ap.add_argument("--min-site-n", dest="min_site_n", type=int, default=0,
                    help="exclui sites com min(n_ASD,n_TD) < N (sensibilidade)")
    main(**vars(ap.parse_args()))
