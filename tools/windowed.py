"""
Windowed ABIDE dataset — sliding-window dynamic functional connectivity for MOSAIC.

Each subject's ROI time series (N, T) is segmented into overlapping windows of length L,
stride S; per window we compute the Pearson FC C_k (N x N, Eq. 1). A subject becomes a bag
of K_i windows -> the input MOSAIC's MIL consumes. K_i varies (scan length differs per site),
handled by padding + mask in `collate_windows`.

Reuses ABIDEDataset's file walking, phenotype lookup, and site mapping; only the per-subject
processing/segmentation differs.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np
import torch

from tools.data_loader import ABIDEDataset


def compute_window_fc(ts: np.ndarray, window_len: int, stride: int) -> np.ndarray:
    """Segment (N, T) time series into windows and return per-window Pearson FC.

    Returns (K, N, N) float32. If T < window_len, returns a single window over the full
    series so every subject yields >= 1 window.
    """
    n, t = ts.shape
    starts = list(range(0, max(1, t - window_len + 1), stride))
    mats = []
    with np.errstate(invalid="ignore", divide="ignore"):  # constant ROIs -> NaN, handled below
        for s0 in starts:
            w = ts[:, s0:s0 + window_len]
            if w.shape[1] < window_len:
                continue
            c = np.corrcoef(w)
            c = np.nan_to_num(c, nan=0.0, posinf=1.0, neginf=-1.0)
            mats.append(c.astype(np.float32))
        if not mats:  # series shorter than one window
            c = np.nan_to_num(np.corrcoef(ts), nan=0.0, posinf=1.0, neginf=-1.0)
            mats.append(c.astype(np.float32))
    return np.stack(mats, axis=0)


class WindowedABIDE(ABIDEDataset):
    """ABIDE dataset yielding (corr_windows (K,N,N), label, site_id, meta) per subject."""

    def __init__(
        self,
        root_dir: str,
        sites: Sequence[str],
        window_len: int = 64,
        stride: int = 8,
        site_mapper: Optional[dict] = None,
    ):
        self.window_len = window_len
        self.stride = stride
        # window_size passed to parent is unused here (we override _process_data), but keep it
        # equal to window_len for clarity.
        super().__init__(root_dir, sites, window_size=window_len,
                         input_mode="time_series", site_mapper=site_mapper)

    def _process_data(self):
        """Store full-length (N, T) series untruncated (parent truncates/pads — we don't)."""
        self.samples = []
        self.sample_labels = []
        self.sample_site_ids = []
        self.sample_file_ids = []
        self.sample_meta = []
        for idx, file_path in enumerate(self.file_list):
            site = self.file_sites[idx]
            import os
            file_id = self._get_key(os.path.basename(file_path))
            site_id = self.site_mapper[site]
            meta = self._get_meta(file_id, site)
            try:
                data = np.loadtxt(file_path).transpose()  # (N, T)
            except Exception:
                continue
            if data.ndim != 2:
                continue
            self.samples.append(data.astype(np.float32))
            self.sample_labels.append(self.labels[idx])
            self.sample_site_ids.append(site_id)
            self.sample_file_ids.append(file_id)
            self.sample_meta.append(meta)

    def __getitem__(self, idx: int):
        corr = compute_window_fc(self.samples[idx], self.window_len, self.stride)  # (K,N,N)
        corr = torch.from_numpy(corr)
        label = torch.LongTensor([self.sample_labels[idx]])
        site_id = torch.LongTensor([self.sample_site_ids[idx]])
        meta = self.sample_meta[idx]
        return corr, label, site_id, meta


def collate_windows(batch):
    """Pad a list of (corr (K,N,N), label, site, meta) to a batch.

    Returns:
        corr:  (B, Kmax, N, N) float32, zero-padded
        mask:  (B, Kmax) bool, True = real window
        labels:(B,) long
        sites: (B,) long
        metas: list[dict] length B
    """
    corrs, labels, sites, metas = zip(*batch)
    B = len(corrs)
    N = corrs[0].shape[-1]
    Kmax = max(c.shape[0] for c in corrs)
    out = torch.zeros(B, Kmax, N, N, dtype=torch.float32)
    mask = torch.zeros(B, Kmax, dtype=torch.bool)
    for b, c in enumerate(corrs):
        k = c.shape[0]
        out[b, :k] = c
        mask[b, :k] = True
    labels = torch.cat(labels).long()
    sites = torch.cat(sites).long()
    return out, mask, labels, sites, list(metas)
