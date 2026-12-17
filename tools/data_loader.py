import os
from typing import Dict, List, Literal, Optional, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

# 17 prefix-aggregated ABIDE I sites (sub-sites collapse by prefix: CMU_a/b->CMU,
# Leuven_1/2->Leuven, MaxMun_a-d->MaxMun, UCLA_1/2->UCLA, UM_1/2->UM).
# NOTE: OHSU (26 subjects) was previously MISSING here, so detect_sites silently dropped
# it (16 sites = 1009 subjects; +OHSU = the full 1035). Counting sub-sites separately
# gives the ~20 "sites" some papers report.
GLOBAL_SITES = [
    "NYU", "UCLA", "UM", "USM", "KKI", "Leuven", "MaxMun", "Pitt",
    "Trinity", "Yale", "Caltech", "CMU", "Olin", "SBL", "SDSU", "Stanford", "OHSU"
]
GLOBAL_SITE_MAPPER = {s: i for i, s in enumerate(GLOBAL_SITES)}


class ABIDECorrelationDataset(Dataset):
    """ABIDE dataset using pre-computed or on-the-fly correlation matrices.
    
    This dataset loads correlation matrices instead of raw time series,
    which is the standard approach in brain network analysis literature.

    __getitem__ returns:
        sample: (N_rois, N_rois) or (N_windows, N_rois, N_rois)
        label:  (1,) LongTensor (ASD=1, Control=0)
        site_id: (1,) LongTensor (global stable site id)
        meta: dict with keys: file_id, site
    """

    def __init__(
        self,
        correlation_dir: str,
        sites: Sequence[str],
        use_windows: bool = False,  # If True, return (N_windows, N_rois, N_rois); else average
        site_mapper: Optional[Dict[str, int]] = None,
    ):
        """
        Args:
            correlation_dir: Path to directory with pre-computed correlation files
                            (e.g., /path/to/BrainPrompt/data/correlation)
            sites: List of site names to include
            use_windows: If True, return all temporal windows; else average to single matrix
            site_mapper: Optional custom site-to-id mapping
        """
        self.correlation_dir = correlation_dir
        self.sites = list(sites) if isinstance(sites, (list, tuple)) else [sites]
        self.use_windows = use_windows
        self.site_mapper = site_mapper or GLOBAL_SITE_MAPPER

        self.samples: List[np.ndarray] = []
        self.labels: List[int] = []
        self.site_ids: List[int] = []
        self.metas: List[Dict] = []
        
        self._load_data()

    def _load_data(self):
        """Load pre-computed correlation matrices for all sites."""
        for site in self.sites:
            if site not in self.site_mapper:
                print(f"[WARN] Site {site} not in mapper, skipping")
                continue
            
            site_id = self.site_mapper[site]
            site_dir = os.path.join(self.correlation_dir, site)
            
            # Try to find correlation files
            x_file = os.path.join(site_dir, f"{site}_15_site_X_matrix.npy")
            y_file = os.path.join(site_dir, f"{site}_15_site_Y1.npy")
            
            if not os.path.exists(x_file):
                # Try flat format
                x_file = os.path.join(site_dir, f"{site}_15_site_X1.npy")
            
            if not os.path.exists(x_file) or not os.path.exists(y_file):
                print(f"[WARN] Correlation files not found for site {site}, skipping")
                continue
            
            X = np.load(x_file)  # (N, 25, 116, 116) or (N, 25, 6670)
            Y = np.load(y_file)  # (N,)
            
            # Replace NaN/Inf
            X = np.nan_to_num(X, nan=0, posinf=1, neginf=-1)
            
            for i in range(len(Y)):
                if self.use_windows:
                    sample = X[i]  # (25, 116, 116) or (25, 6670)
                else:
                    # Average across windows
                    sample = X[i].mean(axis=0)  # (116, 116) or (6670,)
                
                self.samples.append(sample)
                self.labels.append(int(Y[i]))
                self.site_ids.append(site_id)
                self.metas.append({"file_id": f"{site}_{i}", "site": site})
        
        print(f"[INFO] Loaded {len(self.samples)} samples from {len(self.sites)} sites")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        sample = torch.FloatTensor(self.samples[idx])
        label = torch.LongTensor([self.labels[idx]])
        site_id = torch.LongTensor([self.site_ids[idx]])
        meta = self.metas[idx]
        return sample, label, site_id, meta


class ABIDEDataset(Dataset):
    """ABIDE time-series dataset with sliding windows.

    __getitem__ returns:
        sample: (N, 1, T) for time_series mode, (N, N) for correlation mode
        label:  (1,) LongTensor (ASD=1, Control=0)
        site_id: (1,) LongTensor (global stable site id)
        meta: dict with keys: file_id, age, sex, site
    """

    def __init__(
        self,
        root_dir: str,
        sites: Sequence[str],
        window_size: int = 150,  # Treated as fixed sequence length (padding/truncating)
        atlas: str = "AAL",
        site_mapper: Optional[Dict[str, int]] = None,
        input_mode: Literal["time_series", "correlation"] = "time_series",
    ):
        self.root_dir = root_dir
        self.sites = list(sites) if isinstance(sites, (list, tuple)) else [sites]
        self.window_size = window_size
        self.atlas = atlas
        self.site_mapper = site_mapper or GLOBAL_SITE_MAPPER
        self.input_mode = input_mode

        self.pheno_path = self._find_pheno_file(root_dir)
        self.pheno_data = pd.read_csv(self.pheno_path)

        self.file_list: List[str] = []
        self.labels: List[int] = []
        self.file_sites: List[str] = []
        self._collect_files()

        self.samples: List[np.ndarray] = []
        self.sample_labels: List[int] = []
        self.sample_site_ids: List[int] = []
        self.sample_file_ids: List[str] = []
        self.sample_meta: List[Dict] = []
        self._process_data()
        
        if self.input_mode == "correlation":
            print(f"[INFO] ABIDEDataset: Using correlation mode (computing PCC from time series)")

    def _find_pheno_file(self, root_dir: str) -> str:
        path1 = os.path.join(os.path.dirname(os.path.dirname(root_dir)), "Phenotypic_V1_0b_preprocessed1.csv")
        candidates = [
            path1,
            os.path.join(root_dir, "../../../../Phenotypic_V1_0b_preprocessed1.csv"),
            os.path.join(root_dir, "../../Phenotypic_V1_0b_preprocessed1.csv"),
        ]
        for p in candidates:
            if os.path.exists(p):
                return p
        raise FileNotFoundError(f"Could not find Phenotypic_V1_0b_preprocessed1.csv near {root_dir}")

    def _get_key(self, filename: str) -> str:
        parts = filename.split("_")
        key = ""
        for part in parts:
            if part == "rois":
                key = key[:-1]
                break
            key += part + "_"
        return key

    def _get_label(self, file_id: str) -> Optional[int]:
        row = self.pheno_data[self.pheno_data["FILE_ID"] == file_id]
        if row.empty:
            return None
        dx_group = int(row["DX_GROUP"].values[0])
        if dx_group == 1:
            return 1
        if dx_group == 2:
            return 0
        return None

    def _get_meta(self, file_id: str, site: str) -> Dict:
        row = self.pheno_data[self.pheno_data["FILE_ID"] == file_id]
        meta = {"file_id": file_id, "site": site}

        if row.empty:
            meta.update({"age": "NA", "sex": "NA"})
            return meta

        age = row["AGE_AT_SCAN"].values[0] if "AGE_AT_SCAN" in row else None
        sex = row["SEX"].values[0] if "SEX" in row else None

        if pd.isna(age):
            age = "NA"
        if pd.isna(sex):
            sex = "NA"
        else:
            sex = "M" if int(sex) == 1 else ("F" if int(sex) == 2 else str(sex))

        meta.update({"age": float(age) if age != "NA" else "NA", "sex": sex})
        return meta

    def _collect_files(self):
        for site in self.sites:
            if site not in self.site_mapper:
                continue
            for root, _, files in os.walk(self.root_dir):
                for file in files:
                    if not file.endswith(".1D"):
                        continue
                    if not file.startswith(site):
                        continue
                    file_path = os.path.join(root, file)
                    file_id = self._get_key(file)
                    label = self._get_label(file_id)
                    if label is None:
                        continue
                    self.file_list.append(file_path)
                    self.labels.append(label)
                    self.file_sites.append(site)

    def _compute_correlation(self, time_series: np.ndarray) -> np.ndarray:
        """Compute Pearson correlation matrix from time series.
        
        Args:
            time_series: (N_rois, T) time series data
            
        Returns:
            (N_rois, N_rois) correlation matrix
        """
        # np.corrcoef computes correlation between rows
        corr = np.corrcoef(time_series)
        # Replace NaN/Inf (can happen with constant signals)
        corr = np.nan_to_num(corr, nan=0, posinf=1, neginf=-1)
        return corr.astype(np.float32)

    def _process_data(self):
        """Loads all subjects, pad/truncate to self.window_size (T)."""
        for idx, file_path in enumerate(self.file_list):
            site = self.file_sites[idx]
            file_id = self._get_key(os.path.basename(file_path))
            site_id = self.site_mapper[site]
            meta = self._get_meta(file_id, site)

            try:
                data = np.loadtxt(file_path).transpose() # (N_rois, T_time)
            except Exception:
                continue

            # Standardize length (T) to self.window_size
            # 1. Truncate if too long
            if data.shape[1] > self.window_size:
                data = data[:, :self.window_size]
            # 2. Pad if too short
            elif data.shape[1] < self.window_size:
                pad_width = self.window_size - data.shape[1]
                # Pad with zeros at the end of time dim
                data = np.pad(data, ((0, 0), (0, pad_width)), mode='constant')

            # If correlation mode, compute correlation matrix
            if self.input_mode == "correlation":
                data = self._compute_correlation(data)  # (N_rois, N_rois)

            self.samples.append(data)
            self.sample_labels.append(self.labels[idx])
            self.sample_site_ids.append(site_id)
            self.sample_file_ids.append(file_id)
            self.sample_meta.append(meta)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        if self.input_mode == "correlation":
            # Correlation mode: (N_rois, N_rois)
            sample = torch.FloatTensor(self.samples[idx])
        else:
            # Time series mode: (N_rois, 1, T)
            sample = torch.FloatTensor(self.samples[idx]).unsqueeze(1)
        
        label = torch.LongTensor([self.sample_labels[idx]])
        site_id = torch.LongTensor([self.sample_site_ids[idx]])
        meta = self.sample_meta[idx]
        return sample, label, site_id, meta
    
    @property
    def num_rois(self) -> int:
        """Return number of ROIs in the dataset."""
        if len(self.samples) == 0:
            return 0
        if self.input_mode == "correlation":
            return self.samples[0].shape[0]
        else:
            return self.samples[0].shape[0]