"""Pass marks for R1 and R2 (spec section 7), fixed before running.

R1 (bars, 500k, frozen):
  1. pooled >= 47.3% and pooled above the best parked paddle with z > 3;
  2. shown - hidden with z > 3 in at least 3 of 4 modules;
  3. at least 35% in each half of the court in at least 3 of 4 modules;
  4. junk aversion (lags 0-19, miss - hit, SD of calm play) below -1 in at least 3 of 4
     modules over 400-500k.
R2 (pixels, judged at 500k, frozen):
  1. shown - hidden with z > 3 in at least 2 of 4 modules;
  2. junk aversion as R1 mark 4 (read as "in at least 3 of 4 modules", spec 10b; awaiting
     the user's confirmation; the pixel reference passes under either reading).
"""
from __future__ import annotations

import numpy as np

from .serves import z_test


def _per_module(arm: dict, seeds) -> tuple:
    """Hits and serves per module and half, pooled over seeds: (I, 2) arrays."""
    h = sum(np.array(arm[s]["fresh_hits"]) for s in seeds)
    n = sum(np.array(arm[s]["fresh_serves"]) for s in seeds)
    return h, n


def play_marks(frozen: dict, best_parked: dict) -> dict:
    seeds = sorted(frozen["arms"]["shown"])
    hs, ns = _per_module(frozen["arms"]["shown"], seeds)
    hh, nh = _per_module(frozen["arms"]["hidden"], seeds)
    I = hs.shape[0]
    mods = []
    for i in range(I):
        a, b = int(hs[i].sum()), int(ns[i].sum())
        c, d = int(hh[i].sum()), int(nh[i].sum())
        mods.append({
            "shown": a / b if b else float("nan"), "n_shown": b,
            "hidden": c / d if d else float("nan"), "n_hidden": d,
            "shown_minus_hidden_pts": 100 * (a / b - c / d) if b and d else float("nan"),
            "z_shown_hidden": z_test(a, b, c, d),
            "upper": float(hs[i, 0] / ns[i, 0]) if ns[i, 0] else float("nan"),
            "lower": float(hs[i, 1] / ns[i, 1]) if ns[i, 1] else float("nan"),
            "n_upper": int(ns[i, 0]), "n_lower": int(ns[i, 1]),
        })
    ph, pn = int(hs.sum()), int(ns.sum())
    return {"modules": mods, "pooled": ph / pn, "pooled_n": pn,
            "best_parked": best_parked["rate"], "best_parked_n": best_parked["serves"],
            "z_pooled_vs_parked": z_test(ph, pn, best_parked["hits"], best_parked["serves"])}


def judge_r1(play: dict, aversion: list) -> dict:
    mods = play["modules"]
    m1 = bool(play["pooled"] >= 0.473 and play["z_pooled_vs_parked"] > 3)
    m2 = bool(sum(bool(m["z_shown_hidden"] > 3) for m in mods) >= 3)
    m3 = bool(sum(bool(m["upper"] >= 0.35 and m["lower"] >= 0.35) for m in mods) >= 3)
    m4 = bool(sum(v is not None and v < -1 for v in aversion) >= 3)
    return {"R1.1": m1, "R1.2": m2, "R1.3": m3, "R1.4": m4, "pass": m1 and m2 and m3 and m4}


def judge_r2(play: dict, aversion: list) -> dict:
    mods = play["modules"]
    m1 = bool(sum(bool(m["z_shown_hidden"] > 3) for m in mods) >= 2)
    m2 = bool(sum(v is not None and v < -1 for v in aversion) >= 3)
    return {"R2.1": m1, "R2.2": m2, "pass": m1 and m2,
            "R2.2_any_module_reading": bool(sum(v is not None and v < -1 for v in aversion) >= 1)}
