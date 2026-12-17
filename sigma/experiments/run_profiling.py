"""GATE 1 — orquestra extração → perfilamento site×dx → decisão stop/go (+ figura/tabela).

Uso:
  python -m sigma.experiments.run_profiling --n-subjects 60      # validação numa fatia real
  python -m sigma.experiments.run_profiling                       # ABIDE I completo
"""
from __future__ import annotations

import argparse

from sigma import config
from sigma.experiments.extract import FeatureExtractionTools
from sigma.eval.profiling import ProfileTools, gate1_decision
from sigma.eval.figures import FigureTools


def main(n_subjects=None, n_jobs=-1):
    config.setup_determinism()
    tag = str(n_subjects or "all")
    data_dir = str(config.DATA_ROOT / "abide_func")
    cache_dir = str(config.OUTPUTS / "cache")

    ext = FeatureExtractionTools(data_dir=data_dir, cache_dir=cache_dir,
                                 fd_thresh=config.FD_THRESH, n_jobs=n_jobs)
    print(f"[1/3] timeseries (n_subjects={tag}) ...")
    data = ext.build_timeseries(n_subjects=n_subjects)
    print(f"      sujeitos pós-QC: {len(data['ts'])} | sites: {sorted(set(data['sites']))}")

    print("[2/3] extraindo famílias (FORMA/AMPLITUDE/FC) ...")
    fams = ext.extract_families(data["ts"], tag=tag)
    families = {"AMPLITUDE": fams["AMPLITUDE"], "FORMA": fams["FORMA"], "FC": fams["FC"]}

    print("[3/3] perfilamento + GATE 1 ...")
    pt = ProfileTools(seed=config.SEED)
    profile = pt.profile(families, data["y"], data["sites"])
    print(profile.round(3).to_string())

    dec = gate1_decision(profile, fc_name="FC")
    print("\n" + "=" * 70 + f"\nGATE 1: {dec.reason}\n" + "=" * 70)

    out = config.OUTPUTS / "profiling"
    out.mkdir(parents=True, exist_ok=True)
    profile.to_csv(out / f"profile_{tag}.csv")
    FigureTools.profiling_plane(profile, out / f"plane_{tag}.png")
    (out / f"gate1_{tag}.txt").write_text(dec.reason + "\n")
    print(f"\nsalvos em {out}/ (profile_{tag}.csv, plane_{tag}.png, gate1_{tag}.txt)")
    return dec


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-subjects", type=int, default=None)
    ap.add_argument("--n-jobs", type=int, default=-1)
    main(**{"n_subjects": ap.parse_args().n_subjects, "n_jobs": ap.parse_args().n_jobs})
