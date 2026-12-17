"""Dataset que retorna matriz de FC (Pearson) computada sobre a série BOLD completa.

Herda de RawBOLDDataset para garantir:
  - mesma seleção de sujeitos e rótulos
  - z-score por ROI (idêntico ao pipeline raw BOLD)
  - série completa (sem truncamento para window_size)

Retorna (fc, label, site_id, meta) onde fc é (N, N) float32.
"""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader

from tools.raw_bold import RawBOLDDataset


class FCDataset(RawBOLDDataset):
    """RawBOLDDataset que retorna matriz de FC (N, N) em vez de série BOLD bruta."""

    def __getitem__(self, idx: int):
        ts = self.samples[idx].copy()                        # (N, T)
        mean = ts.mean(axis=1, keepdims=True)
        std  = ts.std(axis=1,  keepdims=True) + 1e-8
        ts   = (ts - mean) / std                             # z-score por ROI

        with np.errstate(invalid="ignore"):
            fc = np.corrcoef(ts)                             # (N, N)
        fc = np.nan_to_num(fc, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)

        label   = torch.LongTensor([self.sample_labels[idx]])
        site_id = torch.LongTensor([self.sample_site_ids[idx]])
        return torch.from_numpy(fc), label, site_id, self.sample_meta[idx]


def collate_fc(batch):
    """Collate para FCDataset — sem padding (todas as FC têm o mesmo tamanho N×N)."""
    fcs, labels, sites, metas = zip(*batch)
    return (
        torch.stack(fcs),     # (B, N, N)
        torch.cat(labels),    # (B,)
        torch.cat(sites),     # (B,)
        list(metas),
    )
