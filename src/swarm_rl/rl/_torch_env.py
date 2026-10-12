"""Thread configuration applied before torch import to enforce single-threading."""

from __future__ import annotations

import contextlib
import os
import sys

_THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")

if "torch" not in sys.modules:
    for _var in _THREAD_VARS:
        os.environ.setdefault(_var, "1")

import torch  # noqa: E402 -- the thread variables above must be set first

torch.set_num_threads(1)
with contextlib.suppress(RuntimeError):  # already initialised elsewhere
    torch.set_num_interop_threads(1)

__all__ = ["torch"]
