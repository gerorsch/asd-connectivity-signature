"""Loader de MAPAS VOXELWISE do PCP (reho/alff/falff/vmhc/degree_*) + fenótipo, para
decoding linear sob LOSO com mapa de coeficientes interpretável no espaço do cérebro.

Espelha a disciplina de `roiseries.py` (y=(DX_GROUP==1)→ASD=1, sites=SITE_ID, QC func_mean_fd),
mas em vez de séries .1D carrega volumes .nii.gz e vetoriza com uma MÁSCARA FIXA (GM MNI ∩
cobertura), de modo que o índice de voxel é o MESMO em todos os sujeitos e folds — condição
para o mapa de estabilidade entre folds ser bem-definido voxel-a-voxel.
"""
from __future__ import annotations

from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd


def load_voxelmaps(maps_dir: str, pheno_csv: str, derivative: str,
                   fd_thresh: float = 0.2, limit: int = 0) -> dict:
    """Casa arquivos <FILE_ID>_<derivative>.nii.gz com o fenótipo, aplicando o QC de FD.

    Retorna caminhos (NÃO carrega os volumes — o NiftiMasker faz isso no runner), rótulos e
    metadados alinhados. y=(DX_GROUP==1)→ASD=1; sites=SITE_ID; descarta func_mean_fd >= fd_thresh.
    """
    suffix = f"_{derivative}.nii.gz"
    pheno = pd.read_csv(pheno_csv).set_index("FILE_ID")
    paths, y, sites, fd, fids, age, sex = [], [], [], [], [], [], []
    for f in sorted(glob(str(Path(maps_dir) / f"*{suffix}"))):
        fid = Path(f).name[: -len(suffix)]
        if fid not in pheno.index:
            continue
        row = pheno.loc[fid]
        mean_fd = float(row["func_mean_fd"])
        if not (mean_fd < fd_thresh):            # QC idêntico ao roiseries.py
            continue
        paths.append(f)
        y.append(int(int(row["DX_GROUP"]) == 1))
        sites.append(str(row["SITE_ID"]))
        fd.append(mean_fd)
        fids.append(fid)
        age.append(float(row["AGE_AT_SCAN"]))
        sex.append(int(row["SEX"]))
        if limit and len(paths) >= limit:
            break
    return dict(paths=paths, y=np.array(y), sites=np.array(sites), fd=np.array(fd),
                fids=fids, age=np.array(age), sex=np.array(sex))


def build_group_mask(paths, coverage: float = 0.9):
    """Máscara FIXA = GM MNI (resampleada ao grid dos dados) ∩ voxels finitos e não-nulos em
    >= `coverage` dos sujeitos. Label-agnóstica e site-agnóstica (só geometria) → sem leakage;
    idêntica em todos os folds. Retorna (mask_img nibabel, ref_img).
    """
    import nibabel as nib
    from nilearn.datasets import load_mni152_gm_mask
    from nilearn.image import resample_to_img

    ref = nib.load(paths[0])
    gm = load_mni152_gm_mask()
    gm_r = resample_to_img(gm, ref, interpolation="nearest", force_resample=True,
                           copy_header=True)
    gm_bool = np.asarray(gm_r.get_fdata()) > 0.5

    # cobertura: fração de sujeitos com valor finito e != 0 em cada voxel
    shape = ref.shape[:3]
    cov = np.zeros(shape, dtype=np.float32)
    for p in paths:
        d = np.asarray(nib.load(p).get_fdata())
        cov += (np.isfinite(d) & (d != 0)).astype(np.float32)
    cov /= len(paths)

    mask_bool = gm_bool & (cov >= coverage)
    mask_img = nib.Nifti1Image(mask_bool.astype(np.uint8), ref.affine, ref.header)
    return mask_img, ref
