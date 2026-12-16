"""Per-step trace of every module metric and the game's state (spec 6.1). Harness only:
nothing logged is ever fed back to the module."""
from __future__ import annotations

from pathlib import Path

import numpy as np

MOD_FIELDS = ("R", "C", "P", "lam", "norm", "raw", "bore", "temp", "DA", "chi2", "strain", "inh",
              "err", "zf", "f_loss", "vbar")
SHEET_FIELDS = ("ce", "var", "cov", "out_mse", "m", "ach", "outlook")
GAME_FIELDS = ("a", "hit", "miss", "junk", "paused", "yp", "yb", "xb", "contact", "approach", "dist")
PPO_FIELDS = ("pi", "v", "H", "clipfrac", "ratio0")


def mod_columns() -> list:
    return list(MOD_FIELDS) + [f"{f}{s + 1}" for f in SHEET_FIELDS for s in range(3)]


class Trace:
    """Buffers rows and writes a chunk file per `chunk` steps (and at every checkpoint)."""

    def __init__(self, folder: Path, n_modules: int, chunk: int):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.I = n_modules
        self.chunk = chunk
        self.cols = mod_columns()
        self._reset()

    def _reset(self):
        n = self.chunk
        self.steps = np.zeros(n, np.int64)
        self.mod = np.full((n, self.I, len(self.cols)), np.nan, np.float32)
        self.game = np.zeros((n, self.I, len(GAME_FIELDS)), np.float32)
        self.ppo = np.full((n, len(PPO_FIELDS)), np.nan, np.float32)
        self.k = 0

    def add(self, t: int, log: dict, info: dict, ppo: dict | None) -> None:
        k = self.k
        self.steps[k] = t
        row = self.mod[k]
        for j, f in enumerate(MOD_FIELDS):
            row[:, j] = log[f]
        j0 = len(MOD_FIELDS)
        for i, f in enumerate(SHEET_FIELDS):
            if f in log:
                row[:, j0 + 3 * i:j0 + 3 * i + 3] = log[f]
        g = self.game[k]
        for j, f in enumerate(GAME_FIELDS):
            g[:, j] = info[f]
        if ppo is not None:
            self.ppo[k] = [ppo[f] for f in PPO_FIELDS]
        self.k += 1

    def flush(self) -> Path | None:
        if self.k == 0:
            return None
        k = self.k
        path = self.folder / f"trace_{self.steps[0]:07d}_{self.steps[k - 1]:07d}.npz"
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, steps=self.steps[:k], mod=self.mod[:k], game=self.game[:k], ppo=self.ppo[:k],
                 mod_cols=np.array(self.cols), game_cols=np.array(GAME_FIELDS), ppo_cols=np.array(PPO_FIELDS))
        tmp.replace(path)
        self._reset()
        return path

    @property
    def full(self) -> bool:
        return self.k >= self.chunk


def chunk_files(folder: Path) -> list:
    return sorted(Path(folder).glob("trace_*_*.npz"))


def chunk_range(path: Path) -> tuple:
    a, b = path.stem.split("_")[1:3]
    return int(a), int(b)


def load_trace(folder: Path, fields=("R",), game_fields=("hit", "miss"), t_max: int | None = None) -> dict:
    """Concatenate chunks into arrays: steps (T,), each module field (T, I), each game field (T, I)."""
    files = chunk_files(folder)
    parts = []
    for f in files:
        lo, hi = chunk_range(f)
        if t_max is not None and lo > t_max:
            continue
        with np.load(f) as z:
            cols = list(z["mod_cols"])
            gcols = list(z["game_cols"])
            d = {"steps": z["steps"]}
            for fl in fields:
                d[fl] = z["mod"][:, :, cols.index(fl)]
            for fl in game_fields:
                d[fl] = z["game"][:, :, gcols.index(fl)]
            parts.append(d)
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    if t_max is not None:
        keep = out["steps"] <= t_max
        out = {k: v[keep] for k, v in out.items()}
    if not np.all(np.diff(out["steps"]) == 1):
        raise ValueError("trace steps are not contiguous")
    return out
