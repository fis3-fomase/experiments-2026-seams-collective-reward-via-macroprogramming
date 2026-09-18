"""Thread configuration applied before torch import to enforce single-threading."""


from __future__ import annotations

import os
import sys

_THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")

if "torch" not in sys.modules:
    for _var in _THREAD_VARS:
        os.environ.setdefault(_var, "1")

import torch

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:  # pragma: no cover - already initialised elsewhere
    pass

__all__ = ["torch"]
