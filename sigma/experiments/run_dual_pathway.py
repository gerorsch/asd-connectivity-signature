"""Replicação do dual-pathway (Han et al. 2026) na NOSSA coorte, sob DOIS protocolos.

DESENHO 2×2 (a razão de existir deste script):

                        | split estratificado POR SITE (deles) | LOSO (nosso)
    dual-pathway (GAT)  | célula A — âncora de sanidade         | célula C — O EXPERIMENTO
    linear (logreg L2)  | célula B — âncora de sanidade         | célula D — 0.724 conhecido

O que cada célula serve:
  A/B  validam o PORTE. Se A não reproduzir ~0.73 do paper, o port está errado e a célula C não
       vale nada. B deve reproduzir aproximadamente o baseline linear deles no mesmo split.
  C    é o resultado novo: a conclusão "GDL não ajuda" sobrevive quando o site de teste é inédito?
  D    é a nossa âncora publicada (0.724 pooled cc200).

POR QUE 2×2 E NÃO SÓ "rodar o modelo deles sob LOSO": a alegação do Han é RELATIVA (GDL vs
modelos simples), e vazamento de site infla plausivelmente os dois. Sem as células A/B não dá
para distinguir "o protocolo muda o ranking" de "a coorte é outra" ou "o port tem bug".

O SPLIT DELES (auditado em RethinkingBCA/source/dataset/dataloader.py:217 + abide.py:79):
  `init_stratified_dataloader(cfg, *datasets)` recebe `site` na posição do parâmetro `stratified`
  ⇒ StratifiedShuffleSplit ESTRATIFICADO POR SITE, 70/10/20. Não é vazamento acidental de um split
  aleatório: o desenho GARANTE que todo site apareça em treino, validação e teste.

DESVIO CONSCIENTE: o original padroniza a série BOLD com média/desvio globais de TODOS os sujeitos
(abide.py:26-29). Aqui a padronização é ajustada só no treino, nos dois protocolos. É um escalar
global (efeito desprezível), mas num paper sobre protocolo não podemos ter nem essa fresta.

Rodar:  python -m sigma.experiments.run_dual_pathway --protocol stratified --repeats 10
        python -m sigma.experiments.run_dual_pathway --protocol loso
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

from sigma import config
from sigma.eval.loso import loso_splits
from sigma.experiments.braingnn_data import build_connectomes
from sigma.experiments.roiseries import load_roiseries
from sigma.experiments.run_tangent_loso import _ROIS
from sigma.models.dual_pathway import DualPathway, cosine_lr, mixup

DEV = "cuda" if torch.cuda.is_available() else "cpu"


# ── dados ────────────────────────────────────────────────────────────────────
def load_cohort(atlas="cc200", strategy="filt_global", trunc=None):
    sub, suffix = _ROIS[atlas]
    d = load_roiseries(str(config.DATA_ROOT / "ABIDE_I" / "cpac" / strategy / sub),
                       str(config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv"),
                       suffix, fd_thresh=config.FD_THRESH)
    y = d["y"].astype(int); sites = np.asarray(d["sites"])
    lens = [t.shape[0] for t in d["ts"]]
    T = int(min(lens)) if trunc is None else int(trunc)
    ts = np.stack([t[:T].T for t in d["ts"]]).astype(np.float32)      # (N, R, T)
    fc, _ = build_connectomes(d["ts"], tag=f"{atlas}_{strategy}")     # (N, R, R) Pearson
    fc = np.nan_to_num(fc).astype(np.float32)
    print(f"[dados] N={len(y)} ASD={int(y.sum())} · R={ts.shape[1]} · T={T} "
          f"(séries {min(lens)}–{max(lens)} vols, truncadas) · sites={len(set(sites))}", flush=True)
    return ts, fc, y, sites


def build_adj(fc: np.ndarray) -> np.ndarray:
    """sparse_ratio=1 + only_positive_corr=True + binary_sparse=True do original:
    adjacência binária r>0, com self-loops."""
    a = (fc > 0).astype(np.float32)
    for i in range(a.shape[0]):
        np.fill_diagonal(a[i], 1.0)
    return a


# ── treino do dual-pathway (fiel ao runscript ABIDE) ─────────────────────────
def train_dual(ts, fc, adj, y, tr, va, te, *, epochs=100, pretrain=50, batch=16,
               base_lr=1e-4, target_lr=1e-5, wd=1e-4, seed=0, ts_hidden=32, node_emb=32,
               gnn_hidden=32, gnn_layers=2, gnn_heads=2, verbose=False):
    """Retorna (auc_teste_na_melhor_época_de_validação, auc_validação, época)."""
    torch.manual_seed(seed); np.random.seed(seed)
    R = ts.shape[1]

    mu, sd = ts[tr].mean(), ts[tr].std()          # padronização ajustada SÓ no treino
    tsn = (ts - mu) / (sd + 1e-8)

    Ts = torch.from_numpy(tsn).to(DEV)
    Fc = torch.from_numpy(fc).to(DEV)
    Ad = torch.from_numpy(adj).to(DEV)
    Y1 = torch.from_numpy(np.eye(2, dtype=np.float32)[y]).to(DEV)     # one-hot p/ mixup soft

    model = DualPathway(R, ts_hidden, node_emb, gnn_hidden, gnn_layers, gnn_heads).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=base_lr, weight_decay=wd)
    lossf = nn.CrossEntropyLoss(reduction="sum")

    steps_per_epoch = (len(tr) - 1) // batch + 1
    total_steps = steps_per_epoch * epochs
    g = torch.Generator(device=DEV); g.manual_seed(seed)

    @torch.no_grad()
    def evaluate(idx):
        model.eval()
        ps = []
        for s in range(0, len(idx), 64):
            b = idx[s:s + 64]
            out = model(Ts[b], Fc[b], Ad[b])
            ps.append(torch.softmax(out, dim=1)[:, 1].cpu())
        p = torch.cat(ps).numpy()
        return roc_auc_score(y[idx], p) if len(set(y[idx])) > 1 else np.nan

    best_va, best_te, best_ep, step = -np.inf, np.nan, -1, 0
    for ep in range(epochs):
        # schedule do original: via linear congelada até `pretrain`, contador de passo reinicia lá
        model.set_pathway_trainable(ep >= pretrain)
        if ep == pretrain:
            step = 0

        model.train()
        perm = torch.randperm(len(tr), generator=g, device=DEV).cpu().numpy()
        for s in range(0, len(perm) - batch + 1, batch):        # drop_last=True
            b = tr[perm[s:s + batch]]
            step += 1
            lr = cosine_lr(step, total_steps, base_lr, target_lr)
            for pg in opt.param_groups:
                pg["lr"] = lr

            xb, fb, yb = mixup(Ts[b], Fc[b], y=Y1[b], alpha=1.0, generator=g)
            out = model(xb, fb, Ad[b])                          # adjacência NÃO é misturada
            loss = lossf(out, yb)
            opt.zero_grad(); loss.backward(); opt.step()

        va_auc, te_auc = evaluate(va), evaluate(te)
        if va_auc > best_va:
            best_va, best_te, best_ep = va_auc, te_auc, ep
        if verbose and ep % 10 == 0:
            print(f"    ep{ep:3d} val={va_auc:.3f} test={te_auc:.3f} lr={lr:.2e}", flush=True)

    del Ts, Fc, Ad, Y1, model
    torch.cuda.empty_cache()
    return float(best_te), float(best_va), best_ep


def train_linear(fc, y, tr, te, C=0.01):
    """Baseline: logreg L2 na FC vetorizada — o mesmo do feature_pipeline (0.724 pooled cc200)."""
    R = fc.shape[1]
    iu = np.triu_indices(R, k=1)
    X = fc[:, iu[0], iu[1]]
    sc = StandardScaler().fit(X[tr])
    clf = LogisticRegression(C=C, max_iter=2000).fit(sc.transform(X[tr]), y[tr])
    p = clf.predict_proba(sc.transform(X[te]))[:, 1]
    return p


# ── protocolos ───────────────────────────────────────────────────────────────
def _collapse_rare(strat, min_count=2):
    """StratifiedShuffleSplit exige ≥2 membros por estrato. A nossa coorte tem sites minúsculos
    (CMU n=2), que o abide.npy deles não tem. Singletons são reetiquetados com o estrato MODAL
    (não num bucket 'rare' próprio, que pode ele mesmo ficar com 1 membro). Afeta 1–2 sujeitos:
    eles entram no sorteio como se fossem do site maior."""
    vals, counts = np.unique(strat, return_counts=True)
    rare = set(vals[counts < min_count])
    if not rare:
        return np.asarray(strat)
    modal = vals[np.argmax(counts)]
    return np.array([modal if s in rare else s for s in strat])


def split_stratified_by_site(y, sites, seed):
    """Réplica do init_stratified_dataloader: 70/10/20 estratificado POR SITE."""
    n = len(y)
    n_tr, n_va = int(n * 0.7), int(n * 0.1)
    n_te = n - n_tr - n_va
    s1 = StratifiedShuffleSplit(n_splits=1, train_size=n_tr, test_size=n_va + n_te,
                                random_state=seed)
    tr, rest = next(s1.split(np.zeros(n), _collapse_rare(sites)))
    s2 = StratifiedShuffleSplit(n_splits=1, train_size=n_te, random_state=seed)
    te_i, va_i = next(s2.split(np.zeros(len(rest)), _collapse_rare(sites[rest])))
    return tr, rest[va_i], rest[te_i]


def carve_validation(y, sites, tr_idx, seed, frac=1 / 8):
    """LOSO: valida com uma fatia dos SITES DE TREINO (o site de teste nunca é tocado)."""
    strat = _collapse_rare(np.array([f"{s}_{l}" for s, l in zip(sites[tr_idx], y[tr_idx])]))
    sss = StratifiedShuffleSplit(n_splits=1, test_size=frac, random_state=seed)
    a, b = next(sss.split(np.zeros(len(tr_idx)), strat))
    return tr_idx[a], tr_idx[b]


def run(atlas="cc200", strategy="filt_global", protocol="loso", repeats=10, epochs=100,
        pretrain=50, seed0=0, trunc=None, verbose=False):
    ts, fc, y, sites = load_cohort(atlas, strategy, trunc)
    adj = build_adj(fc)
    out = {"atlas": atlas, "strategy": strategy, "protocol": protocol, "N": int(len(y)),
           "epochs": epochs, "pretrain_epochs": pretrain, "folds": []}

    if protocol == "stratified":
        print(f"\n=== CÉLULAS A/B — split 70/10/20 ESTRATIFICADO POR SITE ({repeats} repetições) "
              f"===\n{'rep':<6}{'dual AUC':>10}{'linear AUC':>12}{'val':>8}{'ep':>5}", flush=True)
        for r in range(repeats):
            t0 = time.time()
            tr, va, te = split_stratified_by_site(y, sites, seed0 + r)
            d_auc, d_val, d_ep = train_dual(ts, fc, adj, y, tr, va, te, epochs=epochs,
                                            pretrain=pretrain, seed=seed0 + r, verbose=verbose)
            p = train_linear(fc, y, tr, te)
            l_auc = roc_auc_score(y[te], p)
            out["folds"].append(dict(rep=r, dual_auc=d_auc, linear_auc=float(l_auc),
                                     val_auc=d_val, best_epoch=d_ep, n_test=int(len(te))))
            print(f"{r:<6}{d_auc:>10.3f}{l_auc:>12.3f}{d_val:>8.3f}{d_ep:>5}"
                  f"   ({time.time()-t0:.0f}s)", flush=True)

    elif protocol == "loso":
        splits = loso_splits(sorted(set(sites)))
        print(f"\n=== CÉLULAS C/D — LOSO ({len(splits)} sites) ===\n"
              f"{'site':<18}{'n':>5}{'dual AUC':>10}{'linear AUC':>12}{'val':>8}{'ep':>5}",
              flush=True)
        allp_d, allp_l, ally = [], [], []
        for test_site, train_sites in splits:
            t0 = time.time()
            tr_all = np.where(np.isin(sites, list(train_sites)))[0]
            te = np.where(sites == test_site)[0]
            tr, va = carve_validation(y, sites, tr_all, seed0)
            d_auc, d_val, d_ep = train_dual(ts, fc, adj, y, tr, va, te, epochs=epochs,
                                            pretrain=pretrain, seed=seed0, verbose=verbose)
            p = train_linear(fc, y, tr_all, te)
            l_auc = roc_auc_score(y[te], p) if len(set(y[te])) > 1 else np.nan
            out["folds"].append(dict(site=str(test_site), n_test=int(len(te)), dual_auc=d_auc,
                                     linear_auc=float(l_auc), val_auc=d_val, best_epoch=d_ep))
            allp_l.extend(p); ally.extend(y[te])
            print(f"{str(test_site):<18}{len(te):>5}{d_auc:>10.3f}{l_auc:>12.3f}{d_val:>8.3f}"
                  f"{d_ep:>5}   ({time.time()-t0:.0f}s)", flush=True)
        out["linear_pooled"] = float(roc_auc_score(ally, allp_l))

    d = np.array([f["dual_auc"] for f in out["folds"]], dtype=float)
    l = np.array([f["linear_auc"] for f in out["folds"]], dtype=float)
    out["dual_mean"], out["dual_std"] = float(np.nanmean(d)), float(np.nanstd(d))
    out["linear_mean"], out["linear_std"] = float(np.nanmean(l)), float(np.nanstd(l))
    print(f"\ndual-pathway = {out['dual_mean']:.3f} ± {out['dual_std']:.3f}"
          f" · linear = {out['linear_mean']:.3f} ± {out['linear_std']:.3f}"
          f" · Δ = {out['dual_mean']-out['linear_mean']:+.3f}", flush=True)
    if protocol == "stratified":
        print("REFERÊNCIA do paper (ABIDE, split deles): dual-pathway 0.732 · melhor baseline "
              "0.737. Se as células A/B não chegarem perto, o port está errado.", flush=True)

    path = config.OUTPUTS / f"dual_pathway_{protocol}_{atlas}_{strategy}.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"[saved] {path.name}", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", choices=list(_ROIS), default="cc200")
    ap.add_argument("--strategy", default="filt_global")
    ap.add_argument("--protocol", choices=["stratified", "loso"], default="loso")
    ap.add_argument("--repeats", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--pretrain", type=int, default=50)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--trunc", type=int, default=None, help="comprimento fixo da série (default: mínimo da coorte)")
    ap.add_argument("--verbose", action="store_true")
    t0 = time.time()
    run(**vars(ap.parse_args()))
    print(f"[done] {time.time()-t0:.0f}s", flush=True)
