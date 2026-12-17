"""GATE 1 sobre séries ROI já em disco (cc200/cc400) — decisão go/no-go SEM baixar func_preproc.

Uso:
  python -m sigma.experiments.run_gate --atlas cc400
"""
from __future__ import annotations

import argparse

from sigma import config
from sigma.experiments.roiseries import load_roiseries
from sigma.experiments.extract import FeatureExtractionTools
from sigma.eval.profiling import ProfileTools, gate1_decision
from sigma.eval.figures import FigureTools

_ROIS = {
    "cc400": ("rois_cc400", "_rois_cc400.1D"),
    "cc200": ("rois_cc200", "_rois_cc200.1D"),
}


def main(atlas="cc400", strategy="filt_global", n_jobs=-1):
    config.setup_determinism()
    sub, suffix = _ROIS[atlas]
    tag = f"{atlas}_{strategy}"
    rois_dir = str(config.DATA_ROOT / "ABIDE_I" / "cpac" / strategy / sub)
    pheno = str(config.DATA_ROOT / "ABIDE_I" / "Phenotypic_V1_0b_preprocessed1.csv")

    print(f"[1/3] carregando séries {tag} + fenótipo (QC FD<{config.FD_THRESH}) ...")
    data = load_roiseries(rois_dir, pheno, suffix, fd_thresh=config.FD_THRESH)
    print(f"      sujeitos pós-QC: {len(data['ts'])} | sites ({len(set(data['sites']))}): "
          f"{sorted(set(data['sites']))}")
    print(f"      ASD={int(data['y'].sum())}  TD={int((data['y']==0).sum())}")

    print("[2/3] extraindo famílias FORMA/AMPLITUDE/FC (paralelo, cacheado) ...")
    ext = FeatureExtractionTools(data_dir="-", cache_dir=str(config.OUTPUTS / "cache"),
                                 n_jobs=n_jobs)
    fams = ext.extract_families(data["ts"], tag=tag)
    families = {"AMPLITUDE": fams["AMPLITUDE"], "FORMA": fams["FORMA"], "FC": fams["FC"]}

    print("[3/3] perfilamento site×dx + GATE 1 ...")
    profile = ProfileTools(seed=config.SEED).profile(families, data["y"], data["sites"])
    print("\n" + profile.round(3).to_string())
    dec = gate1_decision(profile, fc_name="FC")
    print("\n" + "=" * 72 + f"\nGATE 1 [{tag}]: {dec.reason}\n" + "=" * 72)

    out = config.OUTPUTS / "profiling"
    out.mkdir(parents=True, exist_ok=True)
    profile.to_csv(out / f"profile_{tag}.csv")
    FigureTools.profiling_plane(profile, out / f"plane_{tag}.png")
    (out / f"gate1_{tag}.txt").write_text(profile.round(4).to_string() + "\n\n" + dec.reason + "\n")
    print(f"\nsalvos em {out}/ (profile_{tag}.csv, plane_{tag}.png, gate1_{tag}.txt)")
    return dec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--atlas", choices=list(_ROIS), default="cc400")
    ap.add_argument("--strategy", default="filt_global",
                    choices=["filt_global", "filt_noglobal", "nofilt_global", "nofilt_noglobal"])
    ap.add_argument("--n-jobs", type=int, default=-1)
    a = ap.parse_args()
    main(atlas=a.atlas, strategy=a.strategy, n_jobs=a.n_jobs)
