"""Baixa + parseia os stats FreeSurfer (sMRI) do ABIDE-PCP → features estruturais por sujeito (via MULTIMODAL).

Por sujeito (file_id): baixa aseg.stats (volumes subcorticais) + lh/rh.aparc.stats (córtex Desikan: área, volume,
espessura, curvatura por região) do S3 do PCP. Parser próprio (texto). Volumes normalizados por eTIV (remove
tamanho de cabeça). Alinha com y/sites da nossa coorte. Cache em outputs/cache/smri_<atlas>.npz.

  python -m sigma.experiments.fetch_abide_smri
"""
from __future__ import annotations

import time
import urllib.request

import numpy as np
from joblib import Parallel, delayed

from sigma import config
from sigma.experiments.roiseries import load_roiseries

_S3 = "https://s3.amazonaws.com/fcp-indi/data/Projects/ABIDE_Initiative/Outputs/freesurfer/5.1"
_CACHE = config.OUTPUTS / "cache" / "fs_stats"


def _dl(fid, fname):
    """Baixa (cacheado) um .stats. Retorna o texto ou None se 404 (sujeito sem FreeSurfer)."""
    _CACHE.mkdir(parents=True, exist_ok=True)
    p = _CACHE / f"{fid}__{fname}"
    if p.exists():
        return p.read_text() if p.stat().st_size > 0 else None
    try:
        txt = urllib.request.urlopen(f"{_S3}/{fid}/stats/{fname}", timeout=30).read().decode()
        p.write_text(txt); return txt
    except Exception:
        p.write_text(""); return None                       # marca ausência (cache negativo)


def _parse_aseg(txt):
    """aseg.stats → {StructName: Volume_mm3} + eTIV. Volume é col 4 (0-idx 3), StructName col 5 (idx 4)."""
    out, etiv = {}, np.nan
    for ln in txt.splitlines():
        if ln.startswith("# Measure EstimatedTotalIntraCranialVol"):
            etiv = float(ln.split(",")[-2])
        if ln.startswith("#") or not ln.strip():
            continue
        c = ln.split()
        if len(c) >= 5:
            out[f"aseg_{c[4]}"] = float(c[3])
    return out, etiv


def _parse_aparc(txt, hemi):
    """aparc.stats → por região: SurfArea, GrayVol, ThickAvg, MeanCurv. Cols: StructName NumVert SurfArea
    GrayVol ThickAvg ThickStd MeanCurv ..."""
    out = {}
    for ln in txt.splitlines():
        if ln.startswith("#") or not ln.strip():
            continue
        c = ln.split()
        if len(c) >= 7:
            r = c[0]
            out[f"{hemi}_{r}_area"] = float(c[2]); out[f"{hemi}_{r}_vol"] = float(c[3])
            out[f"{hemi}_{r}_thick"] = float(c[4]); out[f"{hemi}_{r}_curv"] = float(c[6])
    return out


def _one(fid):
    a, l, r = _dl(fid, "aseg.stats"), _dl(fid, "lh.aparc.stats"), _dl(fid, "rh.aparc.stats")
    if a is None or l is None or r is None:
        return fid, None
    feats, etiv = _parse_aseg(a)
    feats.update(_parse_aparc(l, "lh")); feats.update(_parse_aparc(r, "rh"))
    if etiv and etiv == etiv:                                # normaliza volumes por eTIV (tamanho de cabeça)
        for k in list(feats):
            if k.endswith("_vol") or k.startswith("aseg_"):
                feats[k] = feats[k] / etiv
    return fid, feats


def main(atlas="cc200", strategy="filt_global", n_jobs=16):
    sub = {"cc200": ("rois_cc200", "_rois_cc200.1D")}[atlas]
    data = load_roiseries(str(config.DATA_ROOT / "ABIDE_I" / "cpac" / strategy / sub[0]),
                          str(config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv"),
                          sub[1], fd_thresh=config.FD_THRESH)
    fids, y, sites = data["fids"], data["y"], data["sites"]
    print(f"[smri] {len(fids)} sujeitos · baixando stats FreeSurfer (n_jobs={n_jobs})…", flush=True)
    t0 = time.time()
    res = Parallel(n_jobs=n_jobs)(delayed(_one)(f) for f in fids)
    got = {f: d for f, d in res if d is not None}
    print(f"[smri] {len(got)}/{len(fids)} têm FreeSurfer · {time.time()-t0:.0f}s", flush=True)
    cols = sorted(set().union(*[set(d) for d in got.values()]))
    X = np.full((len(fids), len(cols)), np.nan, np.float32)
    have = np.zeros(len(fids), bool)
    ci = {c: i for i, c in enumerate(cols)}
    for k, f in enumerate(fids):
        if f in got:
            have[k] = True
            for c, v in got[f].items():
                X[k, ci[c]] = v
    cache = config.OUTPUTS / "cache" / f"smri_{atlas}_{strategy}.npz"
    np.savez_compressed(cache, X=X, have=have, y=y, sites=sites, feat_names=np.array(cols),
                        fids=np.array(fids))
    print(f"[smri] X{X.shape} ({len(cols)} features estruturais) · {have.sum()} c/ dado · salvo {cache.name}",
          flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-jobs", dest="n_jobs", type=int, default=16)
    main(**vars(ap.parse_args()))
