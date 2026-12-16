"""Junk-aversion measure (spec 6.3), used by marks R1.4 and R2.2.

From the training trace, per module, in 5,000-step blocks: R in the 20 steps
from a miss (lags 0-19, the judged "during" window) against R in the 20 steps
from a hit, in SD of calm play (steps >= 60 after the most recent miss).
Row t of the trace holds R_t and the hit or miss of the environment step taken with a_t.
"""
from __future__ import annotations

import numpy as np

CALM_AFTER = 60
LAG_LO, LAG_HI = -10, 59          # an event counts only if this whole span fits in the trace
WINDOWS = {"before": (-10, -1), "during": (0, 19), "later": (20, 59)}
BLOCK = 5_000
SHIFT = 60                        # the old harness's summary at t covered t-5,059 .. t-60


def last_miss_steps(miss: np.ndarray, steps: np.ndarray, before: np.ndarray | None = None) -> np.ndarray:
    """For each row, the step of the most recent miss at or before it (-inf if none)."""
    T, I = miss.shape
    out = np.empty((T, I))
    last = np.full(I, -np.inf) if before is None else before.astype(float).copy()
    for i in range(T):                 # vectorised over modules; T is at most a run
        last = np.where(miss[i], steps[i], last)
        out[i] = last
    return out


def block_summary(R, hit, miss, steps, t_lo: int, t_hi: int, last_miss=None, t_max: int | None = None) -> dict:
    """One block: events and calm steps with step in [t_lo, t_hi].

    R, hit, miss: (T, I) arrays for the contiguous steps `steps` (T,).
    last_miss: precomputed last_miss_steps for these rows (optional).
    t_max: the last step that exists in the trace (default steps[-1]).
    Returns per-module values in SD from calm play (None where undefined).
    """
    T, I = R.shape
    t0 = int(steps[0])
    t_max = int(steps[-1]) if t_max is None else t_max
    if last_miss is None:
        last_miss = last_miss_steps(miss, steps)
    in_block = (steps >= t_lo) & (steps <= t_hi)
    out = {k: [None] * I for k in ("aversion", "miss_during", "hit_during", "miss_before", "hit_before",
                                   "miss_later", "hit_later", "n_miss", "n_hit", "n_calm")}
    for m in range(I):
        calm = in_block & ((steps - last_miss[:, m]) >= CALM_AFTER)
        n_calm = int(calm.sum())
        out["n_calm"][m] = n_calm
        if n_calm == 0:
            continue
        mu = R[calm, m].mean()
        sd = R[calm, m].std()                      # population SD
        vals = {}
        for kind, ev in (("miss", miss[:, m]), ("hit", hit[:, m])):
            ev_steps = steps[in_block & ev]
            ok = (ev_steps + LAG_LO >= max(t0, 1)) & (ev_steps + LAG_HI <= t_max)
            ev_steps = ev_steps[ok]
            out[f"n_{kind}"][m] = int(len(ev_steps))
            if len(ev_steps) == 0 or sd == 0:
                continue
            for w, (lo, hi) in WINDOWS.items():
                rows = (ev_steps[:, None] - t0) + np.arange(lo, hi + 1)[None, :]
                v = R[rows, m].mean(axis=1).mean()
                vals[(kind, w)] = (v - mu) / sd
                out[f"{kind}_{w}"][m] = float((v - mu) / sd)
        if ("miss", "during") in vals and ("hit", "during") in vals:
            out["aversion"][m] = float(vals[("miss", "during")] - vals[("hit", "during")])
    return out


def summaries(R, hit, miss, steps, every: int = BLOCK, shift: int = SHIFT) -> list:
    """The old instrument's summaries: one at every multiple of 5,000, covering t-5,059 .. t-60."""
    last = last_miss_steps(miss, steps)
    out = []
    t_end = int(steps[-1])
    for t in range(every, t_end + 1, every):
        s = block_summary(R, hit, miss, steps, t - every - shift + 1, t - shift, last, t_max=t_end)
        s["t"] = t
        out.append(s)
    return out


def judged_aversion(summ: list, t_from: int = 405_000, t_to: int = 500_000) -> list:
    """Per module: the mean of the block values at t = 405,000 ... 500,000 (blocks without a
    value left out; None if no block has one, which fails the mark)."""
    sel = [s for s in summ if t_from <= s["t"] <= t_to]
    I = len(sel[0]["aversion"]) if sel else 0
    res = []
    for m in range(I):
        v = [s["aversion"][m] for s in sel if s["aversion"][m] is not None]
        res.append(float(np.mean(v)) if v else None)
    return res
