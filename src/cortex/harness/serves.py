"""Fresh serves and contact heights (spec 3.8), and the z-test (6.2)."""
from __future__ import annotations

import math

import numpy as np

from ..env.pong import CENTRE


class ServeCounter:
    """Counts arrivals per game; judges play on fresh serves only.

    An arrival is a step with a hit or a miss. A fresh-serve arrival is an
    arrival whose previous arrival was a miss (the first serve isn't counted).
    Upper half: contact centre < 42; lower half: >= 42.
    """

    def __init__(self, n_games: int):
        G = n_games
        self.last = np.full(G, -1, dtype=np.int64)       # -1 none yet, 0 hit, 1 miss
        self.hits = np.zeros(G, np.int64)                # all arrivals
        self.arrivals = np.zeros(G, np.int64)
        self.fresh_hits = np.zeros((G, 2), np.int64)     # [:, 0] upper, [:, 1] lower
        self.fresh_serves = np.zeros((G, 2), np.int64)

    def update(self, info: dict) -> np.ndarray:
        hit, miss = info["hit"], info["miss"]
        arrival = hit | miss
        fresh = arrival & (self.last == 1)
        lower = (info["contact"] >= CENTRE).astype(np.int64)
        g = np.nonzero(fresh)[0]
        np.add.at(self.fresh_serves, (g, lower[g]), 1)
        gh = np.nonzero(fresh & hit)[0]
        np.add.at(self.fresh_hits, (gh, lower[gh]), 1)
        self.arrivals += arrival
        self.hits += hit
        self.last = np.where(arrival, np.where(hit, 0, 1), self.last)
        return fresh

    def state(self) -> dict:
        return {k: getattr(self, k).copy() for k in ("last", "hits", "arrivals", "fresh_hits", "fresh_serves")}


def z_test(h1: int, n1: int, h2: int, n2: int) -> float:
    """Two-proportion z-test, pooled variance (6.2)."""
    if n1 == 0 or n2 == 0:
        return float("nan")
    p = (h1 + h2) / (n1 + n2)
    se = math.sqrt(p * (1.0 - p) * (1.0 / n1 + 1.0 / n2))
    if se == 0.0:
        return float("nan")
    return (h1 / n1 - h2 / n2) / se


PARKED_TARGETS = sorted({0.0, 76.0, *[38.0 + 3.0 * k for k in range(-12, 13)]})   # 27 heights
PARKED_COPIES = 4


def parked_actions(yp: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """A parked paddle: up if above its target by > 0.5, down if below, else stay."""
    return np.where(yp > targets + 0.5, 0, np.where(yp < targets - 0.5, 1, 2))


def tracker_actions(yp: np.ndarray, yb: np.ndarray) -> np.ndarray:
    """Ball-following tracker: up if the ball's centre is > 1 px above the paddle's centre."""
    d = (yb + 1.0) - (yp + 4.0)
    return np.where(d < -1.0, 0, np.where(d > 1.0, 1, 2))
