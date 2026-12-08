"""Deterministic VRAM and host memory cleanup helpers for sequential model loading."""

from __future__ import annotations

import gc
from typing import Any


def release_vram(*models: Any) -> None:
    """Release model references and flush Python GC + CUDA cache.

    Required between heavy stages on Tier 1 (4-6 GB VRAM) hardware so that
    only one large audio model occupies GPU memory at a time.
    """
    del models
    gc.collect()
    try:
        import torch  # noqa: PLC0415

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except ImportError:
        pass
