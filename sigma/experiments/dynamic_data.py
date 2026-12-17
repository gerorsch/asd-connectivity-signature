"""Track B — connectoma DINÂMICO por sujeito a partir de janelas deslizantes (ideia do George).

Para cada sujeito, desliza W janelas sobre a série BOLD, computa a correlação por janela, e resume a
TRAJETÓRIA de cada aresta em 3 features:
- média       = acoplamento médio (≈ FC estática → garante o piso 0.76; o componente que JÁ funciona).
- variância   = instabilidade do acoplamento entre janelas (sinal dinâmico; sign-agnostic → robusto a
                subtipo, pois hipo/hiper não cancelam na variância).
- persistência= autocorrelação lag-1 da trajetória da aresta (acoplamento persistente vs piscante).

Resultado: grafo por sujeito (diferente p/ cada um), nó = perfil da correlação MÉDIA (substrato que
funciona), aresta = [média, variância, persistência]. W FIXO por sujeito (janela ∝ T) → nº de janelas
não vira confundidor de site. Cacheado em outputs/cache/dyn_<tag>.npz.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data

from sigma import config

EPS = 1e-8


def _windows_corr(ts: np.ndarray, W: int, frac: float):
    """Correlação por janela. ts (T,R). Retorna (n_win, R, R) com n_win≈W (janela = frac·T, stride p/ W)."""
    T, R = ts.shape
    Lw = max(int(round(frac * T)), 12)
    Lw = min(Lw, T)
    if T <= Lw:                                   # série curta: 1 janela só
        c = np.corrcoef(ts.T)
        return np.nan_to_num(c)[None]
    stride = max(1, (T - Lw) // (W - 1))
    starts = list(range(0, T - Lw + 1, stride))[:W]
    out = np.empty((len(starts), R, R), dtype=np.float32)
    for i, s in enumerate(starts):
        c = np.corrcoef(ts[s:s + Lw].T)
        out[i] = np.nan_to_num(c)
    return out


def _dyn_features(win: np.ndarray):
    """De (n_win,R,R) → (mean, var, persistence) cada (R,R). Persistência = autocorr lag-1 da trajetória."""
    mean = win.mean(0)
    var = win.var(0)
    if win.shape[0] >= 3:
        dc = win - mean[None]
        num = (dc[:-1] * dc[1:]).sum(0)
        den = (dc ** 2).sum(0)
        persist = num / (den + EPS)
    else:
        persist = np.zeros_like(mean)
    for m in (mean, var, persist):
        np.fill_diagonal(m, 0.0)
    return mean.astype(np.float32), var.astype(np.float32), persist.astype(np.float32)


def build_dynamic(ts_list, tag: str, W: int = 20, frac: float = 0.25, cache_dir: Path | None = None):
    """(ou carrega do cache) mean/var/persist por sujeito → 3× (S,R,R)."""
    cache_dir = cache_dir or (config.OUTPUTS / "cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"dyn_{tag}_W{W}_f{frac}.npz"
    if path.exists():
        z = np.load(path)
        return z["mean"], z["var"], z["persist"]
    S = len(ts_list); R = ts_list[0].shape[1]
    mean = np.empty((S, R, R), dtype=np.float32)
    var = np.empty((S, R, R), dtype=np.float32)
    persist = np.empty((S, R, R), dtype=np.float32)
    for i, ts in enumerate(ts_list):
        win = _windows_corr(ts, W, frac)
        mean[i], var[i], persist[i] = _dyn_features(win)
    np.savez_compressed(path, mean=mean, var=var, persist=persist)
    return mean, var, persist


def topk_dyn_edges(mean_i, var_i, persist_i, k: int = 20):
    """Grafo top-k por nó sobre |correlação média|; edge_attr = [média, variância, persistência] (E,3).

    k >= R-1 → full-connected (todas as arestas, sem o prior de correlação na ESTRUTURA; caminho rápido)."""
    R = mean_i.shape[0]
    if k >= R - 1:                                       # full-connected (sem self-loops)
        ii, jj = np.meshgrid(np.arange(R), np.arange(R), indexing="ij")
        mask = ii != jj
        es = np.stack([ii[mask], jj[mask]]).astype(np.int64)
    else:
        a = np.abs(mean_i).copy()
        np.fill_diagonal(a, -1.0)
        knn = np.argsort(-a, axis=1)[:, :k]
        src = np.repeat(np.arange(R), k); dst = knn.reshape(-1)
        e = set()
        for s, d in zip(src.tolist(), dst.tolist()):
            e.add((s, d)); e.add((d, s))
        es = np.array(sorted(e), dtype=np.int64).T
    ei = torch.from_numpy(es)
    ea = np.stack([mean_i[es[0], es[1]], var_i[es[0], es[1]], persist_i[es[0], es[1]]], axis=1)
    return ei, torch.from_numpy(ea.astype(np.float32))


def make_dynamic_dataset(mean, var, persist, y, k: int = 20, node_feat=None):
    """Data por sujeito: x=perfil da correlação MÉDIA (R,R), arestas top-k, edge_attr=[m,v,p], pos=one-hot.

    node_feat (opcional): matriz de features de nó já padronizada (leakage-free). Se None, usa `mean`.
    A seleção de arestas e o edge_attr usam sempre `mean/var/persist` brutos (correlações em [-1,1])."""
    R = mean.shape[1]
    eye = torch.eye(R, dtype=torch.float32)
    nf = mean if node_feat is None else node_feat
    ds = []
    for i in range(mean.shape[0]):
        ei, ea = topk_dyn_edges(mean[i], var[i], persist[i], k=k)
        ds.append(Data(x=torch.from_numpy(nf[i]), edge_index=ei, edge_attr=ea,
                       pos=eye.clone(), y=torch.tensor([int(y[i])], dtype=torch.long)))
    return ds
