"""Seed every random number generator and switch on deterministic kernels.

Call ``set_all`` at the start of every run, before any model or tensor is created.
"""
from __future__ import annotations

import os
import random

CUBLAS_WORKSPACE_CONFIG = ":4096:8"


def set_all(seed: int, deterministic: bool = True) -> None:
    """Seed python, numpy and torch. With ``deterministic`` also force deterministic torch kernels,
    set ``CUBLAS_WORKSPACE_CONFIG`` and, on CPU, pin OpenMP/MKL to one thread."""
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if not deterministic:
        return
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = CUBLAS_WORKSPACE_CONFIG
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if not torch.cuda.is_available():
        os.environ["OMP_NUM_THREADS"] = "1"
        os.environ["MKL_NUM_THREADS"] = "1"
        torch.set_num_threads(1)
