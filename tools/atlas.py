"""
AAL-116 atlas labels + a functional-network grouping (PR-07).

Maps each ROI to one of 9 canonical modules (Yeo-style, derived heuristically from AAL region
names: volumetric AAL doesn't map 1:1 to surface Yeo, so this is a provisional name-based
grouping to be refined with a published AAL->Yeo table). Used by the ROI-aware modular encoder
(PR-07) and biomarker network enrichment (PR-12).
"""
from __future__ import annotations

import csv
import os
from typing import List, Tuple

import numpy as np

_LABELS_CSV = os.path.join(os.path.dirname(os.path.dirname(__file__)), "assets", "aal_roi_labels.csv")

NETWORKS = ["Visual", "Somatomotor", "DorsalAttention", "Salience",
            "Limbic", "Frontoparietal", "DefaultMode", "Subcortical", "Cerebellum"]
_NET_ID = {n: i for i, n in enumerate(NETWORKS)}

# AAL name stem -> network (first matching stem wins; checked longest-first).
_STEM_NET = {
    # Visual
    "Calcarine": "Visual", "Cuneus": "Visual", "Lingual": "Visual",
    "Occipital_Sup": "Visual", "Occipital_Mid": "Visual", "Occipital_Inf": "Visual", "Fusiform": "Visual",
    # Somatomotor
    "Precentral": "Somatomotor", "Postcentral": "Somatomotor", "Paracentral_Lobule": "Somatomotor",
    "Rolandic_Oper": "Somatomotor", "Supp_Motor_Area": "Somatomotor", "Heschl": "Somatomotor",
    # Dorsal attention
    "Parietal_Sup": "DorsalAttention", "Frontal_Sup": "DorsalAttention", "Frontal_Sup_Orb": "DorsalAttention",
    # Salience / ventral attention
    "Insula": "Salience", "Cingulum_Ant": "Salience", "Cingulum_Mid": "Salience",
    # Limbic
    "Amygdala": "Limbic", "Temporal_Pole_Sup": "Limbic", "Temporal_Pole_Mid": "Limbic",
    "Hippocampus": "Limbic", "ParaHippocampal": "Limbic", "Olfactory": "Limbic", "Rectus": "Limbic",
    # Frontoparietal control
    "Frontal_Mid": "Frontoparietal", "Frontal_Mid_Orb": "Frontoparietal",
    "Frontal_Inf_Oper": "Frontoparietal", "Frontal_Inf_Tri": "Frontoparietal", "Frontal_Inf_Orb": "Frontoparietal",
    "Parietal_Inf": "Frontoparietal", "SupraMarginal": "Frontoparietal", "Angular": "Frontoparietal",
    # Default mode
    "Frontal_Sup_Medial": "DefaultMode", "Frontal_Med_Orb": "DefaultMode",
    "Cingulum_Post": "DefaultMode", "Precuneus": "DefaultMode",
    "Temporal_Sup": "DefaultMode", "Temporal_Mid": "DefaultMode", "Temporal_Inf": "DefaultMode",
    # Subcortical
    "Caudate": "Subcortical", "Putamen": "Subcortical", "Pallidum": "Subcortical", "Thalamus": "Subcortical",
}


def _strip_lr(name: str) -> str:
    for suf in ("_L", "_R"):
        if name.endswith(suf):
            return name[: -len(suf)]
    return name


def _assign(name: str) -> str:
    if name.startswith("Cerebelum") or name.startswith("Vermis"):
        return "Cerebellum"
    stem = _strip_lr(name)
    # longest-stem-first so 'Frontal_Sup_Medial' beats 'Frontal_Sup'
    for s in sorted(_STEM_NET, key=len, reverse=True):
        if stem == s or stem.startswith(s):
            return _STEM_NET[s]
    return "DefaultMode"  # fallback (rare); flagged for refinement


def load_labels(path: str = _LABELS_CSV) -> List[str]:
    with open(path, newline="") as f:
        return [row["roi_name"] for row in csv.DictReader(f)]


def module_assignment(path: str = _LABELS_CSV) -> Tuple[np.ndarray, List[str], List[str]]:
    """Return (module_ids (N,), roi_names (N,), network_names list). module_ids index NETWORKS."""
    names = load_labels(path)
    ids = np.array([_NET_ID[_assign(n)] for n in names], dtype=np.int64)
    return ids, names, NETWORKS
