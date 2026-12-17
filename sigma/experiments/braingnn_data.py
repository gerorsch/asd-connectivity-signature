"""Data builder do BrainGNN — connectome por sujeito (receita fiel xxlya/BrainGNN_Pytorch).

- feature de nó  = linha da matriz de PEARSON FC (ℝ^R) — "connection profile", já codifica identidade.
- aresta         = |PARTIAL correlation| por sujeito (LedoitWolf-regularizada, como o nilearn do repo),
                   esparsificada top-k por nó (paper threshold top-10%).
- pos            = one-hot da ROI (identidade R×R) → alimenta a Ra-GConv identity-aware.
- batching INDUTIVO (1 grafo por sujeito) — evita o OOM transdutivo de 884 sujeitos de uma vez.

A parte cara (Pearson + partial corr de todos os sujeitos) é cacheada em outputs/cache/braingnn_<tag>.npz.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from nilearn.connectome import ConnectivityMeasure
from sklearn.covariance import LedoitWolf
from torch_geometric.data import Data

from sigma import config


def _connectomes(ts_list):
    """Pearson FC e partial correlation (LedoitWolf) por sujeito → (S,R,R), (S,R,R)."""
    pear = ConnectivityMeasure(kind="correlation", standardize="zscore_sample")
    part = ConnectivityMeasure(cov_estimator=LedoitWolf(),
                               kind="partial correlation", standardize="zscore_sample")
    fc = pear.fit_transform(ts_list).astype(np.float32)
    pc = part.fit_transform(ts_list).astype(np.float32)
    for m in (fc, pc):                                  # diagonal limpa (auto-conexão não é aresta)
        for i in range(m.shape[0]):
            np.fill_diagonal(m[i], 0.0)
    return fc, pc


def build_connectomes(ts_list, tag: str, cache_dir: Path | None = None):
    """Computa (ou carrega do cache) FC de Pearson e partial correlation de todos os sujeitos."""
    cache_dir = cache_dir or (config.OUTPUTS / "cache")
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"braingnn_{tag}.npz"
    if path.exists():
        z = np.load(path)
        return z["fc"], z["pcorr"]
    fc, pc = _connectomes(ts_list)
    np.savez_compressed(path, fc=fc, pcorr=pc)
    return fc, pc


def topk_edges(pcorr_i: np.ndarray, k: int = 20):
    """Grafo esparso top-k por nó sobre |partial correlation| (simetrizado). Retorna (edge_index, edge_attr)."""
    R = pcorr_i.shape[0]
    a = np.abs(pcorr_i).copy()
    np.fill_diagonal(a, -1.0)
    knn = np.argsort(-a, axis=1)[:, :k]                 # k vizinhos mais fortes por nó
    src = np.repeat(np.arange(R), k)
    dst = knn.reshape(-1)
    # simetriza (união) para grafo não-direcionado
    e = set()
    for s, d in zip(src.tolist(), dst.tolist()):
        e.add((s, d)); e.add((d, s))
    es = np.array(sorted(e), dtype=np.int64).T          # (2, E)
    ei = torch.from_numpy(es)
    w = np.abs(pcorr_i[es[0], es[1]]).astype(np.float32)
    ea = torch.from_numpy(w)[:, None]                   # (E,1) — |partial corr| como peso de aresta
    return ei, ea


def make_dataset(fc: np.ndarray, pcorr: np.ndarray, y, k: int = 20):
    """Lista de Data por sujeito: x=perfil Pearson (R,R), arestas=top-k |partial corr|, pos=one-hot."""
    R = fc.shape[1]
    eye = torch.eye(R, dtype=torch.float32)
    ds = []
    for i in range(fc.shape[0]):
        ei, ea = topk_edges(pcorr[i], k=k)
        ds.append(Data(x=torch.from_numpy(fc[i]), edge_index=ei, edge_attr=ea,
                       pos=eye.clone(), y=torch.tensor([int(y[i])], dtype=torch.long)))
    return ds
