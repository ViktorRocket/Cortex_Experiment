"""Torch settings for every run (spec 5, G2-G3)."""
from __future__ import annotations

import torch


def setup_torch(threads: int = 2) -> None:
    # ERV lives near 1e-3; TF32's 10-bit mantissa would swamp it (N24).
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(False)
    torch.set_num_threads(threads)
