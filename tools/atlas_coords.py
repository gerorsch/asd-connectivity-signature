"""
Centroides (MNI mm) e matriz de distância euclidiana das ROIs dos atlas funcionais
Craddock (CC200/CC400), na MESMA ordem das colunas dos arquivos .1D do PCP.

Fonte do atlas: NIfTI de labels do Preprocessed Connectomes Project (mesmo bucket S3 de
onde vieram as séries .1D) — garante que label k == coluna k do .1D (ordem por construção).

Gera, para cada atlas:
  assets/atlas/<atlas>_centroids.npy   # (N, 3) coordenadas MNI mm, linha i = ROI i (label i+1)
  assets/atlas/<atlas>_dist.npy        # (N, N) distância euclidiana em mm

Uso:
  .venv/bin/python -m tools.atlas_coords          # baixa (se preciso) e constrói cc200 e cc400
"""
from __future__ import annotations

import os
import urllib.request

import numpy as np
import nibabel as nib

S3 = "https://s3.amazonaws.com/fcp-indi/data/Projects/ABIDE_Initiative/Resources"
ATLAS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "assets", "atlas")
ATLASES = {"cc200": 200, "cc400": 392}


def _download(atlas: str) -> str:
    os.makedirs(ATLAS_DIR, exist_ok=True)
    path = os.path.join(ATLAS_DIR, f"{atlas}_roi_atlas.nii.gz")
    if not os.path.exists(path):
        url = f"{S3}/{atlas}_roi_atlas.nii.gz"
        print(f"  baixando {url}")
        urllib.request.urlretrieve(url, path)
    return path


def centroids_and_dist(atlas_path: str):
    """Centro de massa (MNI mm) por label e matriz de distância euclidiana."""
    img = nib.load(atlas_path)
    data = np.asanyarray(img.dataobj)
    affine = img.affine
    # Ordem das colunas no .1D do PCP = labels PRESENTES em ordem crescente (parcels vazios
    # são omitidos). cc200 é contíguo 1..200; cc400 tem 392 presentes dentro de 1..400.
    labels = np.unique(data)
    labels = np.sort(labels[labels != 0])

    cents = np.zeros((len(labels), 3), dtype=np.float64)
    for i, lab in enumerate(labels):
        vox = np.argwhere(data == lab).mean(axis=0)          # centro de massa em voxels
        cents[i] = (affine @ np.append(vox, 1.0))[:3]        # -> MNI mm
    diff = cents[:, None, :] - cents[None, :, :]
    dist = np.sqrt((diff ** 2).sum(-1))
    return cents.astype(np.float32), dist.astype(np.float32)


def load_dist(atlas: str) -> np.ndarray:
    """Carrega a matriz de distância (N, N) em mm do atlas (constrói se ausente)."""
    path = os.path.join(ATLAS_DIR, f"{atlas}_dist.npy")
    if not os.path.exists(path):
        cents, dist = centroids_and_dist(_download(atlas))
        np.save(os.path.join(ATLAS_DIR, f"{atlas}_centroids.npy"), cents)
        np.save(path, dist)
    return np.load(path)


def build_yeo_for_atlas(atlas: str, n_networks: int = 17) -> np.ndarray:
    """Mapeia cada ROI de um atlas (ex.: 'cc400') → rede Yeo-17 por SOBREPOSIÇÃO espacial (moda dos
    voxels), na MESMA ordem das colunas .1D (labels presentes ordenados). 0 = sem rede cortical
    (subcortical/cerebelo). Mesma técnica do Schaefer-Yeo e do Craddock (overlap). Cacheado.
    """
    cache = os.path.join(ATLAS_DIR, f"{atlas}_yeo{n_networks}.npy")
    if os.path.exists(cache):
        return np.load(cache)
    from nilearn import datasets, image
    atlas_path = os.path.join(ATLAS_DIR, f"{atlas}_roi_atlas.nii.gz")
    if not os.path.exists(atlas_path):
        atlas_path = _download(atlas)
    atlas_img = nib.load(atlas_path)
    ad = np.asanyarray(atlas_img.dataobj)
    yeo = datasets.fetch_atlas_yeo_2011(n_networks=n_networks, thickness="thick")
    yeo_img = nib.load(yeo["maps"])
    if yeo_img.ndim == 4:
        yeo_img = image.index_img(yeo_img, 0)
    yeo_r = image.resample_to_img(yeo_img, atlas_img, interpolation="nearest",
                                  force_resample=True, copy_header=True)
    yd = np.asanyarray(yeo_r.dataobj).astype(int)
    labels = np.sort(np.unique(ad[ad != 0]))
    out = np.zeros(len(labels), dtype=np.int64)
    for i, lab in enumerate(labels):
        yv = yd[ad == lab]
        yv = yv[yv > 0]
        out[i] = int(np.bincount(yv).argmax()) if yv.size else 0
    np.save(cache, out)
    return out


def decay_logit_init(dist: np.ndarray, sigma: float) -> np.ndarray:
    """logit(exp(-D²/2σ²)): init de A_logits p/ decaimento gaussiano por distância (mm).

    sigma em mm controla o alcance: ROIs a ~σ mantêm peso ~0.61; a 2σ ~0.14. A diagonal
    recebe peso 1 (auto-conexão). Resultado é o LOGIT, pois A = sigmoid(A_logits) no modelo.
    """
    W = np.exp(-(dist.astype(np.float64) ** 2) / (2.0 * sigma ** 2))
    np.fill_diagonal(W, 1.0)
    W = np.clip(W, 1e-4, 1.0 - 1e-4)
    return np.log(W / (1.0 - W)).astype(np.float32)


def knn_graph_from_dist(dist: np.ndarray, k: int, sigma: float = 20.0):
    """Grafo kNN simétrico por distância: cada ROI liga-se aos k mais próximos.

    Retorna (edge_index (2, E) int64, edge_weight (E,) float32 = exp(-d²/2σ²)).
    Pensado p/ STConv/ASTGCN oficiais do PyG (grafo de grupo fixo, compartilhado no batch).
    """
    N = dist.shape[0]
    # k vizinhos mais próximos (exclui self: posição 0 do argsort é o próprio nó)
    nn_idx = np.argsort(dist, axis=1)[:, 1:k + 1]
    rows = np.repeat(np.arange(N), k)
    cols = nn_idx.reshape(-1)
    # simetriza (união dos dois sentidos) e remove duplicatas
    src = np.concatenate([rows, cols])
    dst = np.concatenate([cols, rows])
    pairs = np.unique(np.stack([src, dst], axis=1), axis=0)
    src, dst = pairs[:, 0], pairs[:, 1]
    d = dist[src, dst].astype(np.float64)
    w = np.exp(-(d ** 2) / (2.0 * sigma ** 2)).astype(np.float32)
    edge_index = np.stack([src, dst], axis=0).astype(np.int64)
    return edge_index, w


def main():
    for atlas, n_expected in ATLASES.items():
        print(f"== {atlas} ==")
        path = _download(atlas)
        cents, dist = centroids_and_dist(path)
        assert cents.shape[0] == n_expected, f"{atlas}: {cents.shape[0]} ROIs != {n_expected}"
        np.save(os.path.join(ATLAS_DIR, f"{atlas}_centroids.npy"), cents)
        np.save(os.path.join(ATLAS_DIR, f"{atlas}_dist.npy"), dist)
        iu = np.triu_indices(len(dist), k=1)
        print(f"  N={cents.shape[0]}  dist(mm): min={dist[iu].min():.1f} "
              f"mediana={np.median(dist[iu]):.1f} max={dist[iu].max():.1f}")
        print(f"  salvo: {atlas}_centroids.npy {cents.shape}, {atlas}_dist.npy {dist.shape}")


if __name__ == "__main__":
    main()
