"""Global determinism (PR-01). One call seeds Python, NumPy, and Torch."""
from __future__ import annotations

import os
import random

import numpy as np


def setup_seed(seed: int, deterministic: bool = True) -> None:
    """Seed all RNGs. If deterministic, force cuDNN/torch deterministic algorithms."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            # opt-in: some ops have no deterministic impl; warn-only to avoid hard crashes
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except TypeError:
                torch.use_deterministic_algorithms(True)
    except ImportError:
        pass
