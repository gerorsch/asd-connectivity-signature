"""Confirmação da estrutura full-connected: multi-seed + teste de PERMUTAÇÃO + correção BH.

Pergunta: a rede tríplice (DMN-Salience-CEN, ASD<TD) que apareceu single-seed é ESTÁVEL e SIGNIFICATIVA,
ou ruído de uma rodada? Procedimento:
1. treina a V2 gated full-connected (k=R-1) em S seeds;
2. por sujeito, reduz o gate da conv1 à matriz rede×rede Yeo-7 (8×8);
3. estatística = média entre seeds de (média_ASD − média_TD) por par de rede;
4. nulo por PERMUTAÇÃO: embaralha rótulos ASD/TD (mesmos sujeitos em todas as seeds), recomputa a
   estatística P vezes → p-valor por par; correção Benjamini-Hochberg sobre os 36 pares.
Reporta os pares ESTÁVEIS (sinal consistente entre seeds) e SIGNIFICATIVOS (q<0.05).
"""
from __future__ import annotations

import json

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from sigma import config
from sigma._reuse import ensure_reuse_on_path
from sigma.experiments.dynamic_data import build_dynamic, make_dynamic_dataset
from sigma.experiments.read_structure import YEO7, _train_all, _zscore
from sigma.experiments.roiseries import load_roiseries

ensure_reuse_on_path()
from tools.atlas_coords import build_yeo_for_atlas  # noqa: E402


def _bh(p, alpha=0.05):
    """Benjamini-Hochberg q-values."""
    p = np.asarray(p, float); n = len(p); order = np.argsort(p)
    ranked = p[order] * n / (np.arange(n) + 1)
    q_sorted = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(n); q[order] = np.clip(q_sorted, 0, 1)
    return q


@torch.no_grad()
def _subject_net_matrices(model, mean, var, persist, y, node, R, device, k, yeo, nnet=7):
    """Por sujeito: gate da conv1 → matriz rede×rede (nnet+1) simetrizada. Retorna (N, 8, 8)."""
    model.eval()
    N = len(y); n = nnet + 1
    out = np.zeros((N, n, n))
    for i in range(N):
        ds = make_dynamic_dataset(mean[i:i+1], var[i:i+1], persist[i:i+1], y[i:i+1], k=k, node_feat=node[i:i+1])
        b = next(iter(DataLoader(ds, batch_size=1))).to(device)
        model(b.x, b.edge_index, b.batch, b.edge_attr, b.pos)
        ei = model.conv1._last_ei.cpu().numpy(); w = model.conv1._last_w.squeeze(-1).cpu().numpy()
        m = ei[0] != ei[1]                                       # sem self-loops
        na, nb, wv = yeo[ei[0][m]], yeo[ei[1][m]], w[m]
        flat = na * n + nb
        S = np.bincount(flat, weights=wv, minlength=n * n).reshape(n, n)
        C = np.bincount(flat, minlength=n * n).reshape(n, n)
        M = np.divide(S, C, out=np.zeros_like(S), where=C > 0)
        out[i] = (M + M.T) / 2                                   # não-direcionado
    return out


def run(atlas="cc200", strategy="filt_global", k=199, l1=0.005, W=20, frac=0.25, epochs=80,
        seeds=None, n_perm=2000, device=None):
    seeds = seeds or config.SEEDS
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    sub = {"cc200": ("rois_cc200", "_rois_cc200.1D")}[atlas]
    data = load_roiseries(str(config.DATA_ROOT / "ABIDE_I" / "cpac" / strategy / sub[0]),
                          str(config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv"),
                          sub[1], fd_thresh=config.FD_THRESH)
    y = data["y"].astype(int)
    mean, var, persist = build_dynamic(data["ts"], tag=f"{atlas}_{strategy}", W=W, frac=frac)
    R = mean.shape[1]
    yeo = build_yeo_for_atlas(atlas, n_networks=7).astype(int)
    print(f"[setup] R={R} · full-connected k={k} · seeds={seeds} · perms={n_perm}", flush=True)

    mats = []                                                    # (S, N, 8, 8)
    for s in seeds:
        model, node = _train_all(mean, var, persist, y, R, device, k, l1, epochs=epochs, seed=s)
        mats.append(_subject_net_matrices(model, mean, var, persist, y, node, R, device, k, yeo))
    mats = np.stack(mats)                                        # (S, N, 8, 8)
    asd, td = (y == 1), (y == 0)

    def stat(labels):                                            # média-entre-seeds de (ASD−TD)
        a, t = labels == 1, labels == 0
        return (mats[:, a].mean(1) - mats[:, t].mean(1)).mean(0)  # (8,8)

    obs = stat(y)
    per_seed = mats[:, asd].mean(1) - mats[:, td].mean(1)        # (S,8,8) p/ consistência de sinal
    sign_cons = (np.sign(per_seed) == np.sign(obs)[None]).mean(0)  # fração de seeds c/ mesmo sinal

    # estabilidade SPLIT-HALF entre seeds: correla o Δ médio das 1as metades vs 2as metades (36 pares).
    # r alto → o Δ agregado convergiu (nº de seeds suficiente); r baixo → ainda instável.
    S = per_seed.shape[0]; iu8 = np.triu_indices(per_seed.shape[1])
    if S >= 2:
        h1 = per_seed[: S // 2].mean(0)[iu8]; h2 = per_seed[S // 2:].mean(0)[iu8]
        seed_stab_r = float(np.corrcoef(h1, h2)[0, 1])
        # CI: distribuição de r sobre partições aleatórias dos seeds em duas metades (quantifica a
        # incerteza do 0.67 pedida no parecer). 2000 partições → mediana + IC 95%.
        rng_ci = np.random.default_rng(1); rs = []
        for _ in range(2000):
            perm = rng_ci.permutation(S)
            a = per_seed[perm[: S // 2]].mean(0)[iu8]; b = per_seed[perm[S // 2:]].mean(0)[iu8]
            rs.append(np.corrcoef(a, b)[0, 1])
        rs = np.array(rs)
        seed_stab_ci = [float(np.percentile(rs, 2.5)), float(np.percentile(rs, 97.5))]
        seed_stab_median = float(np.median(rs))
        np.save(config.OUTPUTS / f"confirm_perseed_{atlas}_{strategy}.npy", per_seed)
    else:
        seed_stab_r = float("nan"); seed_stab_ci = [float("nan")] * 2; seed_stab_median = float("nan")
    print(f"[estabilidade] split-half seed r = {seed_stab_r:.3f}  (S={S} seeds) · "
          f"partições: mediana {seed_stab_median:.3f}, IC95% [{seed_stab_ci[0]:.3f}, {seed_stab_ci[1]:.3f}]",
          flush=True)

    # Dois nulos: (1) GLOBAL (embaralha rótulo em todos) e (2) WITHIN-SITE (embaralha rótulo DENTRO
    # de cada site → preserva composição site×dx). Se um par sobrevive ao within-site, o efeito ASD-TD
    # NÃO é artefato de composição de site (controle de confound de site para a interpretação).
    sites = data["sites"]
    site_groups = [np.where(sites == s)[0] for s in np.unique(sites)]
    rng = np.random.default_rng(0)
    null = np.empty((n_perm, mats.shape[2], mats.shape[3]))
    null_ws = np.empty_like(null)
    yp = y.copy(); yq = y.copy()
    for p in range(n_perm):
        rng.shuffle(yp)
        null[p] = stat(yp)
        for ix in site_groups:                                  # permuta rótulos DENTRO do site
            yq[ix] = rng.permutation(y[ix])
        null_ws[p] = stat(yq)
    pval = (np.abs(null) >= np.abs(obs)[None]).mean(0)           # (8,8) null global
    pval_ws = (np.abs(null_ws) >= np.abs(obs)[None]).mean(0)     # (8,8) null within-site

    # pares triângulo-superior (incl. diagonal)
    n = obs.shape[0]; pairs = [(a, b) for a in range(n) for b in range(a, n)]
    praw = np.array([pval[a, b] for a, b in pairs])
    praw_ws = np.array([pval_ws[a, b] for a, b in pairs])
    q = _bh(praw); q_ws = _bh(praw_ws)
    rows = []
    for (a, b), pr, qq, prw, qqw in zip(pairs, praw, q, praw_ws, q_ws):
        rows.append(dict(net_a=YEO7[a], net_b=YEO7[b], asd_minus_td=round(float(obs[a, b]), 4),
                         sign_consist=round(float(sign_cons[a, b]), 2), p=round(float(pr), 4),
                         q_bh=round(float(qq), 4), sig=bool(qq < 0.05),
                         p_site=round(float(prw), 4), q_bh_site=round(float(qqw), 4),
                         sig_site=bool(qqw < 0.05)))
    rows.sort(key=lambda r: (r["q_bh"], -abs(r["asd_minus_td"])))

    out = dict(atlas=atlas, k=k, l1=l1, seeds=list(seeds), n_perm=n_perm,
               seed_split_half_r=seed_stab_r, seed_split_half_median=seed_stab_median,
               seed_split_half_ci95=seed_stab_ci, pairs=rows)
    path = config.OUTPUTS / f"confirm_structure_{atlas}_{strategy}.json"
    path.write_text(json.dumps(out, indent=2))

    print("\n=== CONFIRMAÇÃO (multi-seed + permutação, full-connected) ===", flush=True)
    print(f"{'par de rede':<34} {'ASD-TD':>8} {'sinal%':>6} {'q(BH)':>7} {'q_site':>7}  sig/site", flush=True)
    for r in rows[:18]:
        nm = f"{r['net_a']} × {r['net_b']}"
        print(f"{nm:<34} {r['asd_minus_td']:+.4f} {r['sign_consist']*100:>5.0f}% {r['q_bh']:>7.4f} "
              f"{r['q_bh_site']:>7.4f}  {'✓' if r['sig'] else ' '}/{'✓' if r['sig_site'] else ' '}", flush=True)
    nsig = sum(r["sig"] for r in rows)
    nsig_site = sum(r["sig"] for r in rows if r["sig_site"])
    print(f"\nSignificativos q<0.05 (null global): {nsig}/{len(rows)} · "
          f"que TAMBÉM sobrevivem ao within-site: {nsig_site}/{nsig}", flush=True)
    print(f"[saved] {path}", flush=True)
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", default="cc200")
    ap.add_argument("--strategy", default="filt_global")
    ap.add_argument("--k", type=int, default=199)
    ap.add_argument("--l1", type=float, default=0.005)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--n-perm", dest="n_perm", type=int, default=2000)
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    run(**vars(ap.parse_args()))
