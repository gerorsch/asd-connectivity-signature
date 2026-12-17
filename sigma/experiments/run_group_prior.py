"""Prior direcional por grupo Yeo: a assinatura ASD (7 pares) acrescenta sinal PREDITIVO?

Motivação. O contraste linear do TCC (run_dmn_linear_confirm) isolou 7 pares Yeo robustos a
permutação+FDR+site+movimento. Pergunta natural: usar esses pares para construir/pesar o grafo
melhora a classificação? Duas armadilhas conhecidas, que este script evita por construção:

(1) SELEÇÃO DURA JÁ PERDEU. top-K por |Z| dá 0.671–0.701 vs 0.724 com todas as arestas
    (feature_pipeline). ROAR mostra que o sinal é DISTRIBUÍDO (remover 40% das mais discriminantes
    custa 0.006, igual ao aleatório). Logo: prior SUAVE, não máscara. Mantemos as 19900 arestas e
    apenas RELAXAMOS a penalização nas arestas dos 7 pares. Se o prior não ajudar, o modelo o
    ignora e voltamos ao baseline → o downside é zero e α=1 reproduz o baseline EXATAMENTE.

(2) CIRCULARIDADE. Os 7 pares saíram de um contraste ajustado sobre os 884 sujeitos, COM rótulo.
    Usá-los para prever o rótulo sob LOSO vaza o site de teste. Por isso rodamos DOIS regimes:
      - group="perfold": os pares são re-derivados DENTRO de cada fold, só com sites de treino
        (top-7 por |Z| do par). Leakage-free — é este o número reportável.
      - group="fixed": os 7 pares fixos do TCC. É um ORÁCULO (teto otimista), não um resultado.
    Se perfold ≈ fixed, a assinatura é estável entre folds; se fixed >> perfold, o ganho era leakage.

CONTROLE NULO (obrigatório): group="random" — conjunto de arestas de MESMO TAMANHO (2598 no cc200)
sorteado ao acaso, mesmo α, vários seeds. Qualquer ganho do prior só conta se exceder este null;
caso contrário o "ganho" é só o efeito de relaxar a penalização de 13% das colunas quaisquer.

MECÂNICA do prior. Penalização L2 diferencial sem sair do sklearn: para ridge, escalar a coluna j
por s_j faz o coeficiente aprendido virar w_j/s_j, logo a penalidade efetiva daquela feature é
dividida por s_j². Então escalar por √α_j (após o StandardScaler, ajustado no treino) ≡ penalizar
aquela aresta por λ/α_j. α>1 = prior a favor (menos penalizada); α<1 = anti-prior (controle).

PESAGEM entre grupos (--weight):
  uniform  — mesmo α para as arestas dos 7 pares (DMN×DMN tem 903 arestas, Subcort×Subcort 120:
             uniform deixa o DMN dominar o orçamento só por ser grande).
  zweight  — α_g proporcional à evidência do par: α_g = 1+(α−1)·|Z_g|/max|Z|.
  sizenorm — α_g compensa o tamanho do bloco: α_g = 1+(α−1)·p̄/p_g (grupos pequenos ganham mais).

Rodar:  python -m sigma.experiments.run_group_prior --atlas cc200
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
from joblib import Parallel, delayed
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from sigma import config
from sigma._reuse import ensure_reuse_on_path
from sigma.eval.loso import loso_splits
from sigma.experiments.feature_pipeline import YEO7
from sigma.experiments.roiseries import load_roiseries
from sigma.experiments.run_dmn_linear_confirm import _net_contrast, _stouffer_Z
from sigma.experiments.run_tangent_loso import _ROIS, _features

ensure_reuse_on_path()
from tools.atlas_coords import build_yeo_for_atlas  # noqa: E402

# Os 7 pares da assinatura (índices Yeo-8; ver YEO7). Ordem = tabela do TCC.
# Subcort/Cereb=0 · Somatomotor=2 · VentralAttn(Sal)=4 · Control(CEN)=6 · Default(DMN)=7
SIGNATURE_7 = [(2, 2), (0, 2), (0, 0), (0, 6), (4, 4), (7, 7), (4, 6)]
N_NET = 8


def _pair_edge_mask(ia, ib, pair):
    """Arestas cujo par de redes {a,b} == pair (não-ordenado)."""
    a, b = pair
    return ((ia == a) & (ib == b)) | ((ia == b) & (ib == a))


def _alphas_for_groups(pairs, pair_Z, ia, ib, alpha, weight):
    """(F,) vetor α por aresta: α nas arestas dos pares do grupo, 1.0 fora."""
    sizes = np.array([_pair_edge_mask(ia, ib, p).sum() for p in pairs], dtype=float)
    absZ = np.array([abs(pair_Z[p[0], p[1]]) for p in pairs], dtype=float)
    if weight == "uniform":
        w = np.ones(len(pairs))
    elif weight == "zweight":
        w = absZ / absZ.max() if absZ.max() > 0 else np.ones(len(pairs))
    elif weight == "sizenorm":
        w = sizes.mean() / sizes
    else:
        raise ValueError(weight)
    av = np.ones(len(ia), dtype=np.float64)
    for p, wg in zip(pairs, w):
        av[_pair_edge_mask(ia, ib, p)] = 1.0 + (alpha - 1.0) * wg
    return np.maximum(av, 1e-6)


def _top_pairs_from_train(X, y, sites, train_sites, ia, ib, k=7):
    """Re-deriva os k pares mais fortes usando SÓ os sites de treino (leakage-free)."""
    Z = _stouffer_Z(X, y, sites, train_sites)
    M = _net_contrast(Z, ia, ib)
    cand = [(a, b) for a in range(N_NET) for b in range(a, N_NET)]
    cand.sort(key=lambda p: -abs(M[p[0], p[1]]))
    return cand[:k], M


def _one_fold(X, y, sites, train_sites, test_site, ia, ib, spec, C):
    """spec: dict(kind=..., alpha=..., weight=..., rng_seed=..., n_edges=...)."""
    tr = np.where(np.isin(sites, list(train_sites)))[0]
    te = np.where(sites == test_site)[0]

    kind, alpha = spec["kind"], spec["alpha"]
    if kind == "none" or alpha == 1.0:
        av = np.ones(X.shape[1])
        pairs_used = []
    elif kind == "fixed":
        _, M = _top_pairs_from_train(X, y, sites, train_sites, ia, ib)   # só p/ pesos z/size
        pairs_used = SIGNATURE_7
        av = _alphas_for_groups(pairs_used, M, ia, ib, alpha, spec["weight"])
    elif kind == "perfold":
        pairs_used, M = _top_pairs_from_train(X, y, sites, train_sites, ia, ib)
        av = _alphas_for_groups(pairs_used, M, ia, ib, alpha, spec["weight"])
    elif kind == "random":
        # controle nulo: MESMO nº de arestas, sorteadas ao acaso. Sorteio fixo por seed (não por
        # fold) para espelhar "um conjunto de arestas escolhido a priori", como a assinatura.
        rng = np.random.default_rng(spec["rng_seed"])
        sel = rng.choice(X.shape[1], spec["n_edges"], replace=False)
        av = np.ones(X.shape[1]); av[sel] = alpha
        pairs_used = []
    else:
        raise ValueError(kind)

    sc = StandardScaler().fit(X[tr])
    s = np.sqrt(av).astype(np.float32)          # escala ⇒ penalidade efetiva λ/α
    Ztr = sc.transform(X[tr]) * s
    Zte = sc.transform(X[te]) * s
    clf = LogisticRegression(C=C, max_iter=2000).fit(Ztr, y[tr])
    p = clf.predict_proba(Zte)[:, 1]
    auc = roc_auc_score(y[te], p) if len(set(y[te])) > 1 else np.nan
    return dict(site=test_site, auc=float(auc), p=p.tolist(), y=y[te].tolist(),
                pairs=[f"{YEO7[a]}×{YEO7[b]}" for a, b in pairs_used])


def _loso(X, y, sites, ia, ib, spec, C, splits, n_jobs):
    res = Parallel(n_jobs=n_jobs, prefer="threads")(
        delayed(_one_fold)(X, y, sites, ts, tst, ia, ib, spec, C) for tst, ts in splits)
    allp = np.array([v for r in res for v in r["p"]])
    ally = np.array([v for r in res for v in r["y"]])
    fold_auc = [r["auc"] for r in res]
    return dict(mean_fold=float(np.nanmean(fold_auc)), pooled=float(roc_auc_score(ally, allp)),
                fold_auc={r["site"]: r["auc"] for r in res},
                pairs_per_fold={r["site"]: r["pairs"] for r in res})


def run(atlas="cc200", strategy="filt_global", C=0.01, n_jobs=-1,
        alphas=(0.25, 0.5, 2.0, 4.0, 8.0, 16.0), weights=("uniform", "zweight", "sizenorm"),
        n_random=5, random_alpha=4.0):
    sub, suffix = _ROIS[atlas]
    d = load_roiseries(str(config.DATA_ROOT / "ABIDE_I" / "cpac" / strategy / sub),
                       str(config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv"),
                       suffix, fd_thresh=config.FD_THRESH)
    y = d["y"].astype(int); sites = d["sites"]
    X = _features(d["ts"], "correlation", f"{atlas}_{strategy}")
    R = d["ts"][0].shape[1]; iu = np.triu_indices(R, k=1)
    yeo = build_yeo_for_atlas(atlas, n_networks=7).astype(int)
    ia, ib = yeo[iu[0]], yeo[iu[1]]
    splits = loso_splits(sorted(set(sites)))
    n_sig = int(sum(_pair_edge_mask(ia, ib, p).sum() for p in SIGNATURE_7))
    print(f"[setup] {atlas}: N={len(y)} ASD={int(y.sum())} · {X.shape[1]} arestas · {len(splits)} folds\n"
          f"        assinatura (7 pares) = {n_sig} arestas ({100*n_sig/X.shape[1]:.1f}%)", flush=True)

    results = {}

    def _record(name, spec):
        t0 = time.time()
        r = _loso(X, y, sites, ia, ib, spec, C, splits, n_jobs)
        r["spec"] = {k: v for k, v in spec.items()}
        results[name] = r
        print(f"{name:<30}{r['mean_fold']:>10.3f}{r['pooled']:>9.3f}   ({time.time()-t0:.0f}s)", flush=True)
        return r

    print("\n=== AUC LOSO (logreg L2, prior por grupo Yeo) ===", flush=True)
    print(f"{'config':<30}{'mean-fold':>10}{'pooled':>9}", flush=True)
    base = _record("baseline (α=1)", dict(kind="none", alpha=1.0, weight="uniform"))

    for kind in ("perfold", "fixed"):
        for weight in weights:
            for a in alphas:
                _record(f"{kind}/{weight}/α={a:g}", dict(kind=kind, alpha=a, weight=weight))

    print(f"\n--- CONTROLE NULO: {n_random} conjuntos aleatórios de {n_sig} arestas, α={random_alpha:g} ---",
          flush=True)
    for s in range(n_random):
        _record(f"random[seed={s}]/α={random_alpha:g}",
                dict(kind="random", alpha=random_alpha, weight="uniform", rng_seed=s, n_edges=n_sig))

    # ── veredito: teste pareado por fold contra o baseline ────────────────────
    print("\n=== TESTE PAREADO POR FOLD (Wilcoxon, vs baseline) ===", flush=True)
    print(f"{'config':<30}{'Δ mean-fold':>13}{'p(Wilcoxon)':>13}{'folds↑':>8}", flush=True)
    bf = base["fold_auc"]
    order = sorted((k for k in results if k != "baseline (α=1)"),
                   key=lambda k: -results[k]["mean_fold"])
    for name in order:
        r = results[name]
        common = [s for s in bf if not np.isnan(bf[s]) and not np.isnan(r["fold_auc"][s])]
        a = np.array([r["fold_auc"][s] for s in common])
        b = np.array([bf[s] for s in common])
        if np.allclose(a, b):
            pw, nup = 1.0, 0
        else:
            pw = float(stats.wilcoxon(a, b, zero_method="zsplit").pvalue)
            nup = int((a > b).sum())
        r["delta_mean_fold"] = float(a.mean() - b.mean())
        r["wilcoxon_p"] = pw
        r["folds_improved"] = nup
        print(f"{name:<30}{a.mean()-b.mean():>+13.4f}{pw:>13.4f}{nup:>4}/{len(common)}", flush=True)

    rnd = [results[k]["pooled"] for k in results if k.startswith("random[")]
    best = max(order, key=lambda k: results[k]["pooled"])
    print(f"\nbaseline pooled = {base['pooled']:.3f}"
          f" · melhor prior = {results[best]['pooled']:.3f} ({best})"
          f" · null aleatório = {np.mean(rnd):.3f} ± {np.std(rnd):.3f}", flush=True)
    print("CRITÉRIO: o prior só conta se (a) supera o baseline com Wilcoxon pareado p<0.05 E "
          "(b) supera a faixa do null aleatório. Caso contrário → a assinatura NÃO carrega sinal "
          "preditivo além do que já está distribuído na FC.", flush=True)

    out = dict(atlas=atlas, strategy=strategy, C=C, N=len(y), n_edges=int(X.shape[1]),
               n_signature_edges=n_sig, signature=[f"{YEO7[a]}×{YEO7[b]}" for a, b in SIGNATURE_7],
               results=results)
    path = config.OUTPUTS / f"group_prior_{atlas}_{strategy}.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"\n[saved] {path.name}", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", choices=list(_ROIS), default="cc200")
    ap.add_argument("--strategy", default="filt_global")
    ap.add_argument("--C", type=float, default=0.01)
    ap.add_argument("--n-jobs", dest="n_jobs", type=int, default=-1)
    ap.add_argument("--alphas", type=float, nargs="+", default=[0.25, 0.5, 2.0, 4.0, 8.0, 16.0])
    ap.add_argument("--weights", nargs="+", default=["uniform", "zweight", "sizenorm"])
    ap.add_argument("--n-random", dest="n_random", type=int, default=5)
    t0 = time.time()
    a = vars(ap.parse_args())
    run(**{**a, "alphas": tuple(a["alphas"]), "weights": tuple(a["weights"])})
    print(f"[done] {time.time()-t0:.0f}s", flush=True)
