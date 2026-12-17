"""
RawBOLDDataset — carrega séries temporais BOLD brutas (N, T) por sujeito.

Complementa o WindowedABIDE sem alterá-lo: usa a mesma base ABIDEDataset para
file-walking, fenótipo e mapeamento de sites, mas entrega o sinal BOLD bruto em
vez de janelas de correlação.

Cada sujeito tem comprimento T variável (depende do site/scan). A função
`collate_raw` trata isso com zero-padding + máscara temporal, análogo ao
`collate_windows` do WindowedABIDE.

__getitem__ retorna:
    bold:    (N, T) float32 — z-score por ROI ao longo de T
    label:   (1,) LongTensor
    site_id: (1,) LongTensor
    meta:    dict com file_id, site, age, sex
"""
from __future__ import annotations

import os
from typing import Optional, Sequence

import numpy as np
import torch

from tools.data_loader import ABIDEDataset


class RawBOLDDataset(ABIDEDataset):
    """ABIDE dataset que entrega séries temporais BOLD brutas (N, T) por sujeito.

    Args:
        root_dir:    Diretório raiz do ABIDE (mesmo usado pelo WindowedABIDE).
        sites:       Sites a incluir.
        max_len:     Se fornecido, trunca cada série em `max_len` timepoints.
                     None = retorna o comprimento original de cada sujeito
                     (use `collate_raw` para lidar com T variável no DataLoader).
        site_mapper: Mapeamento site → int (padrão: GLOBAL_SITE_MAPPER).
    """

    def __init__(
        self,
        root_dir: str,
        sites: Sequence[str],
        max_len: Optional[int] = None,
        site_mapper: Optional[dict] = None,
    ):
        self.max_len = max_len
        # window_size passado ao pai não é usado (sobrescrevemos _process_data),
        # mas mantemos um valor razoável para não confundir logs do pai.
        super().__init__(
            root_dir,
            sites,
            window_size=1,          # inerte — _process_data é sobrescrito
            input_mode="time_series",
            site_mapper=site_mapper,
        )

    # ------------------------------------------------------------------
    # Override: armazena série bruta SEM truncar/paddar (salvo max_len)
    # ------------------------------------------------------------------

    def _process_data(self):
        self.samples = []
        self.sample_labels = []
        self.sample_site_ids = []
        self.sample_file_ids = []
        self.sample_meta = []

        for idx, file_path in enumerate(self.file_list):
            site = self.file_sites[idx]
            file_id = self._get_key(os.path.basename(file_path))
            site_id = self.site_mapper[site]
            meta = self._get_meta(file_id, site)

            try:
                data = np.loadtxt(file_path).transpose()  # (N, T)
            except Exception:
                continue

            if data.ndim != 2:
                continue

            if self.max_len is not None:
                data = data[:, : self.max_len]

            self.samples.append(data.astype(np.float32))
            self.sample_labels.append(self.labels[idx])
            self.sample_site_ids.append(site_id)
            self.sample_file_ids.append(file_id)
            self.sample_meta.append(meta)

    # ------------------------------------------------------------------
    # __getitem__: z-score por ROI, retorna (N, T)
    # ------------------------------------------------------------------

    def __getitem__(self, idx: int):
        ts = self.samples[idx].copy()  # (N, T)

        # Z-score por ROI ao longo da dimensão temporal
        mean = ts.mean(axis=1, keepdims=True)          # (N, 1)
        std = ts.std(axis=1, keepdims=True) + 1e-8     # (N, 1) — evita div/0
        ts = (ts - mean) / std

        bold = torch.from_numpy(ts)                    # (N, T)
        label = torch.LongTensor([self.sample_labels[idx]])
        site_id = torch.LongTensor([self.sample_site_ids[idx]])
        return bold, label, site_id, self.sample_meta[idx]


# ------------------------------------------------------------------
# Collate: trata T variável com zero-padding + máscara
# ------------------------------------------------------------------

def collate_raw(batch):
    """Agrupa (bold (N,T_i), label, site, meta) com padding temporal.

    Returns:
        bold:   (B, N, T_max) float32 — zero-padded
        mask:   (B, T_max) bool — True = timepoint real
        labels: (B,) long
        sites:  (B,) long
        metas:  list[dict] length B
    """
    bolds, labels, sites, metas = zip(*batch)

    B = len(bolds)
    N = bolds[0].shape[0]
    T_max = max(b.shape[1] for b in bolds)

    out = torch.zeros(B, N, T_max, dtype=torch.float32)
    mask = torch.zeros(B, T_max, dtype=torch.bool)

    for b, bold in enumerate(bolds):
        t = bold.shape[1]
        out[b, :, :t] = bold
        mask[b, :t] = True

    labels = torch.cat(labels).long()
    sites = torch.cat(sites).long()
    return out, mask, labels, sites, list(metas)
