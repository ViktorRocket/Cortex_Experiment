"""Named random generators (spec 4.14).

Every part draws from its own generator, seeded from a text name. No code in
the module or the harness may touch a global generator; the tests check that.
"""
from __future__ import annotations

import hashlib

import numpy as np
import torch


def derive_seed(text: str) -> int:
    """First 8 bytes of SHA-256(text), little-endian, top bit cleared."""
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") & 0x7FFF_FFFF_FFFF_FFFF


def torch_generator(name: str, device) -> torch.Generator:
    g = torch.Generator(device=device)
    g.manual_seed(derive_seed(name))
    return g


def numpy_generator(seed: int) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(int(seed)))


def env_seed(seed: int) -> int:
    """The serve generator's seed for an env seed (training 300, tests 995-997)."""
    return derive_seed(f"{seed}:env")


def die_seed(seed: int) -> int:
    """The die arm's generator: "<env seed + 1000>:act"."""
    return derive_seed(f"{seed + 1000}:act")
