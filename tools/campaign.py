"""
Pre-registered ablation campaign (PR-03) — runs the FROZEN family of model variants under the
canonical LOSO harness into one store, so the whole ablation table comes from a single reproducible
run. Two phases: `explore` (few seeds, Gate-1 decision) and `final` (all seeds). See
docs/PREREGISTRATION.md — do not change FROZEN_FAMILY without updating the pre-registration.
"""
from __future__ import annotations

import numpy as np
from omegaconf import OmegaConf

from tools.loso import loso_splits
from tools.seed import setup_seed
from tools.train import train_one_fold, model_tag

# Frozen family of ablation cells (model-config overrides on top of the base config).
FROZEN_FAMILY = [
    {"name": "base", "model": {}},
    {"name": "sparse", "model": {"graph_kind": "sparse"}},
    {"name": "roi", "model": {"roi_aware": True}},
    {"name": "inv", "model": {"adv_site": True, "coral": True}},
    {"name": "sparse_roi", "model": {"graph_kind": "sparse", "roi_aware": True}},
    {"name": "full", "model": {"graph_kind": "sparse", "roi_aware": True,
                               "adv_site": True, "coral": True}},
]

PHASE_SEEDS = {"explore": 2, "final": 5}


def run_campaign(cfg, abide, store, sites, device, phase="explore", dry=False, save_ckpt=False):
    """Run every variant in FROZEN_FAMILY over LOSO x seeds, into `store`. Returns {tag: macro_auc}."""
    OmegaConf.set_struct(cfg, False)
    base_model = OmegaConf.create(OmegaConf.to_container(cfg.model, resolve=True))
    seeds = list(cfg.seeds)[: PHASE_SEEDS.get(phase, 2)]
    splits = loso_splits(sites)
    if dry:
        splits, seeds = splits[:1], seeds[:1]
        cfg.train.epochs = 2

    print(f"[CAMPAIGN] phase={phase} variants={len(FROZEN_FAMILY)} "
          f"folds={len(splits)} seeds={len(seeds)} dry={dry}")
    summary = {}
    for variant in FROZEN_FAMILY:
        cfg.model = OmegaConf.merge(base_model, OmegaConf.create(variant["model"]))
        tag = model_tag(cfg.model)
        sd = (f"outputs/ckpt/{tag}" if save_ckpt else None)
        aucs = []
        for test_site, train_sites in splits:
            for seed in seeds:
                setup_seed(seed)
                auc = train_one_fold(cfg, abide, test_site, train_sites, seed, store,
                                     device=device, max_train=64 if dry else None, save_dir=sd)
                aucs.append(auc)
        summary[tag] = float(np.nanmean(aucs)) if aucs else float("nan")
        print(f"[CAMPAIGN] {tag} macro/micro mean AUC = {summary[tag]:.4f}")
    print("[CAMPAIGN] done:", {k: round(v, 4) for k, v in summary.items()})
    return summary
