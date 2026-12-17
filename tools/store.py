"""
Prediction store (PR-02) — the common substrate for all statistics (PR-03).

Persists one row per (model, site, seed, subject) with the predicted probability and the true
label. Because every model writes subject-aligned predictions to the SAME store, any pair of
models can be compared on identical subjects (paired DeLong / Nadeau-Bengio in PR-03).

Long CSV format (append-only): columns [model, site, seed, file_id, prob, label].
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence, Tuple

import numpy as np
import pandas as pd

COLUMNS = ["model", "site", "seed", "file_id", "prob", "label"]


class PredictionStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(
        self,
        model: str,
        site: str,
        seed: int,
        file_ids: Sequence[str],
        probs: Sequence[float],
        labels: Sequence[int],
    ) -> None:
        if not (len(file_ids) == len(probs) == len(labels)):
            raise ValueError("file_ids, probs, labels must be the same length")
        df = pd.DataFrame({
            "model": model, "site": site, "seed": int(seed),
            "file_id": list(file_ids), "prob": np.asarray(probs, dtype=float),
            "label": np.asarray(labels, dtype=int),
        })
        header = not self.path.exists()
        df.to_csv(self.path, mode="a", header=header, index=False, columns=COLUMNS)

    def load(self) -> pd.DataFrame:
        if not self.path.exists():
            return pd.DataFrame(columns=COLUMNS)
        return pd.read_csv(self.path)

    def models(self) -> list[str]:
        return sorted(self.load()["model"].unique().tolist())

    def paired(
        self, model_a: str, model_b: str, on: Sequence[str] = ("site", "seed", "file_id")
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Aligned (prob_a, prob_b, label) over subjects predicted by BOTH models.

        Inner-join on (site, seed, file_id) guarantees identical subjects -> valid paired tests.
        """
        df = self.load()
        a = df[df.model == model_a]
        b = df[df.model == model_b]
        on = list(on)
        merged = a.merge(b, on=on, suffixes=("_a", "_b"))
        if (merged["label_a"] != merged["label_b"]).any():
            raise ValueError("label mismatch between models on the same subjects")
        return (merged["prob_a"].to_numpy(),
                merged["prob_b"].to_numpy(),
                merged["label_a"].to_numpy())
