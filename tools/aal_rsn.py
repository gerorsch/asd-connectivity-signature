"""
Mapeamento AAL-116 → Resting-State Network (RSN).

Baseado em:
  - Yeo et al. (2011) 7-network parcellation
  - Power et al. (2011) 264-node functional atlas
  - Menon (2011) triple-network model aplicado ao ASD (Uddin et al., 2013)
  - Plitt et al. (2015) análise de RSN no ABIDE-I

As 8 classes RSN definidas:
  0  DMN          Default Mode Network
  1  Salience     Salience / Cingulo-opercular
  2  CEN          Central Executive / Frontoparietal / Language
  3  Motor        Sensorimotor (motor + somatosensory + auditory primário)
  4  Visual       Visual (occipital + calcarina + lingual)
  5  DAN          Dorsal Attention Network
  6  Subcortical  Gânglios da base + tálamo
  7  Cerebellum   Cerebelo + vermes
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path
import torch

RSN_NAMES = ["DMN", "Salience", "CEN", "Motor", "Visual", "DAN", "Subcortical", "Cerebellum"]
N_RSN = len(RSN_NAMES)  # 8

# Regras de prioridade: (substring, rsn_id).
# ORDEM IMPORTA — mais específico antes do mais geral.
_RULES: list[tuple[str, int]] = [
    # ── Cerebelo ─────────────────────────────────────────────────────────────
    ("Cerebelum", 7), ("Vermis", 7),
    # ── Subcortical ──────────────────────────────────────────────────────────
    ("Thalamus", 6), ("Caudate", 6), ("Putamen", 6), ("Pallidum", 6),
    # ── Límbico (antes de regras gerais de temporal/frontal) ─────────────────
    ("Hippocampus", 0),       # hipocampo → DMN (memória episódica)
    ("ParaHippocampal", 0),   # para-hipocampal → DMN
    ("Amygdala", 1),          # amígdala → Salience (processamento emocional)
    # ── Visual ───────────────────────────────────────────────────────────────
    ("Calcarine", 4), ("Cuneus", 4), ("Lingual", 4), ("Occipital", 4),
    # ── Motor / Somatosensorial ───────────────────────────────────────────────
    ("Precentral", 3), ("Postcentral", 3),
    ("Supp_Motor", 3), ("Paracentral", 3),
    ("Rolandic", 3),
    ("Heschl", 3),            # córtex auditório primário → grupo sensorimotor
    # ── Salience (antes de regras gerais de frontal/cingulum) ─────────────────
    ("Insula", 1),            # ínsula anterior: hub central da Salience
    ("Cingulum_Ant", 1),      # cíngulo anterior dorsal (dACC): hub Salience
    ("Olfactory", 1),         # córtex olfatório / vmPFC caudal → Salience
    # ── DMN: medial/orbital e regiões posteriores ─────────────────────────────
    # Regras específicas de Frontal vêm antes das genéricas "Frontal_Sup/Mid/Inf"
    ("Frontal_Sup_Medial", 0),  # mPFC medial superior → DMN
    ("Frontal_Med_Orb", 0),    # mPFC orbital medial → DMN
    ("Frontal_Sup_Orb", 0),    # PFC orbital superior → DMN
    ("Frontal_Mid_Orb", 0),    # PFC orbital médio → DMN
    ("Frontal_Inf_Orb", 0),    # PFC orbital inferior → DMN
    ("Rectus", 0),             # giro reto (vmPFC) → DMN
    ("Cingulum_Post", 0),      # PCC: hub central do DMN
    ("Cingulum_Mid", 0),       # cíngulo médio → DMN
    ("Precuneus", 0),          # pré-cúneo: hub central do DMN
    ("Angular", 0),            # giro angular → DMN (social cognition)
    ("Fusiform", 0),           # giro fusiforme (FFA) → DMN (face/social)
    ("Temporal_Pole", 0),      # polo temporal → DMN/social (antes de Temporal_Sup/Mid)
    ("Temporal_Mid", 0),       # temporal médio → DMN
    ("Temporal_Inf", 0),       # temporal inferior → DMN
    # ── DAN (antes de Parietal_Inf) ──────────────────────────────────────────
    ("Parietal_Sup", 5),       # parietal superior → DAN
    # ── CEN / Executive / Language ───────────────────────────────────────────
    ("Parietal_Inf", 2),       # parietal inferior (IPL) → CEN
    ("SupraMarginal", 2),      # supramarginal → CEN / linguagem
    ("Frontal_Sup", 2),        # DLPFC superior → CEN (após regras Orb/Medial)
    ("Frontal_Mid", 2),        # DLPFC médio → CEN (após regra Orb)
    ("Frontal_Inf", 2),        # pars opercularis/triangularis (Broca) → CEN/lang.
    ("Temporal_Sup", 2),       # STG (Wernicke) → CEN/linguagem
]


def get_rsn_labels(roi_names: list[str]) -> np.ndarray:
    """Retorna array (N,) de int com o índice RSN de cada ROI."""
    labels = []
    for name in roi_names:
        assigned = False
        for keyword, rsn_id in _RULES:
            if keyword in name:
                labels.append(rsn_id)
                assigned = True
                break
        if not assigned:
            labels.append(0)  # fallback: DMN
    return np.array(labels, dtype=np.int64)


def load_aal116_rsn(csv_path: str | Path = "assets/aal_roi_labels.csv") -> torch.Tensor:
    """Carrega os nomes do CSV e retorna tensor (116,) de índices RSN."""
    df = pd.read_csv(csv_path).sort_values("roi_id")
    names = df["roi_name"].tolist()
    labels = get_rsn_labels(names)
    return torch.from_numpy(labels)


def print_rsn_summary(csv_path: str | Path = "assets/aal_roi_labels.csv") -> None:
    """Imprime o mapeamento completo para inspeção."""
    df = pd.read_csv(csv_path).sort_values("roi_id")
    names = df["roi_name"].tolist()
    labels = get_rsn_labels(names)
    print(f"{'ROI':<30} {'RSN':>12}")
    print("-" * 44)
    for name, lbl in zip(names, labels):
        print(f"{name:<30} {RSN_NAMES[lbl]:>12}")
    print()
    for i, rname in enumerate(RSN_NAMES):
        count = int((labels == i).sum())
        print(f"  {rname:<14}: {count:>3} ROIs")


if __name__ == "__main__":
    print_rsn_summary()
