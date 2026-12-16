"""Active Pong, batched over games (spec section 3).

The game side of the electrode rule: this file decides what the screen shows
and what happens after a miss. Everything it reports besides the frame goes to
the harness only; the module receives the frame and its own executed button.
"""
from __future__ import annotations

import numpy as np

from ..seeding import numpy_generator

SIDE = 84
PADDLE_H = 8
PADDLE_MAX = 76.0          # top edge clamp [0, 76]
PADDLE_START = 38.0
BALL = 2
BALL_MAX = 82.0
SPEED = 2.0
SERVE_AT = 41.0            # ball top-left at the serve; centre (42, 42)
CENTRE = 42.0              # court halves split on contact height
MIN_ANGLE = 20.0
SPAN_ANGLE = 40.0          # angles are 20 + 40 * |.|  (20..60 degrees)
UP, DOWN, STAY = 0, 1, 2
MOVES = np.array([-3.0, 3.0, 0.0])            # index order matters (efference one-hot)
DISH_EDGES = np.array([-25.0, -12.5, -5.0, 0.0, 5.0, 12.5, 25.0])

_ROWS = np.arange(SIDE)


def _serve(u: np.ndarray):
    """3.3: theta = sign(u) * (20 + 40|u|) degrees, towards the paddle."""
    theta = np.sign(u) * np.deg2rad(MIN_ANGLE + SPAN_ANGLE * np.abs(u))
    n = u.shape[0]
    return (np.full(n, SERVE_AT), np.full(n, SERVE_AT),
            SPEED * np.sin(theta), -SPEED * np.cos(theta))


class Pong:
    """G independent games sharing one serve generator and one junk generator.

    screen: "pixels" (the court) or "bars" (DishBrain encoding, precooked).
    hidden: the test arm with the ball (pixels) or the bars (bars) hidden.
    pause_frames: length of the freeze after a miss (20 in the references).
    show_junk: whether the frozen frames show junk (True in the references);
        False gives the "silent" control: the same pause with the court shown.
    render: False skips rendering and junk draws (players that don't look).
    """

    def __init__(self, n_games: int, seed: int, screen: str = "pixels", hidden: bool = False,
                 pause_frames: int = 20, show_junk: bool = True, render: bool = True):
        if screen not in ("pixels", "bars"):
            raise ValueError(screen)
        self.G = n_games
        self.screen = screen
        self.hidden = hidden
        self.pause_frames = pause_frames
        self.show_junk = show_junk
        self.render_on = render
        self.serve_rng = numpy_generator(seed)
        self.junk_rng = numpy_generator(seed + 1)

    # ------------------------------------------------------------------ state
    def reset(self) -> np.ndarray:
        G = self.G
        self.yp = np.full(G, PADDLE_START)
        self.counter = np.zeros(G, dtype=np.int64)
        u = self.serve_rng.uniform(-1.0, 1.0, G)       # the reset serves once: one draw per game
        self.yb, self.xb, self.vy, self.vx = _serve(u)
        return self._render(None) if self.render_on else None

    def step(self, actions):
        """3.4. Returns (frame or None, info for the harness)."""
        a = np.asarray(actions, dtype=np.int64)
        paused = self.counter > 0
        yp0, yb0, xb0, vy0, vx0 = self.yp, self.yb, self.xb, self.vy, self.vx

        # 1 paddle
        yp = np.clip(yp0 + MOVES[a], 0.0, PADDLE_MAX)
        # 2 ball
        yb = yb0 + vy0
        xb = xb0 + vx0
        vy = vy0.copy()
        vx = vx0.copy()
        # 3 top and bottom walls: flip, then clamp (not mirror)
        wall = (yb < 0.0) | (yb > BALL_MAX)
        vy = np.where(wall, -vy, vy)
        yb = np.clip(yb, 0.0, BALL_MAX)
        # 4 right wall
        right = xb > BALL_MAX
        vx = np.where(right, -vx, vx)
        xb = np.where(right, BALL_MAX, xb)
        # 5 contact check on every step in the paddle column moving left
        check = (xb < 2.0) & (vx < 0.0)
        overlap = (yb + BALL > yp) & (yb < yp + PADDLE_H)
        hit = check & overlap
        # 6 hit: the contact point sets the outgoing angle
        off = np.clip(((yb + 1.0) - (yp + 4.0)) / 5.0, -1.0, 1.0)
        alpha = np.deg2rad(MIN_ANGLE + SPAN_ANGLE * np.abs(off))
        s = np.where(np.abs(off) <= 1e-6, np.sign(vy), np.sign(off))
        vy = np.where(hit, s * SPEED * np.sin(alpha), vy)
        vx = np.where(hit, SPEED * np.cos(alpha), vx)
        xb = np.where(hit, 2.0, xb)
        # 7 miss
        miss = (xb < 0.0) & ~hit
        contact = yb + 1.0                              # ball centre on this step, before any re-serve

        # 8 pause: a frozen game undoes steps 1-7
        yp = np.where(paused, yp0, yp)
        yb = np.where(paused, yb0, yb)
        xb = np.where(paused, xb0, xb)
        vy = np.where(paused, vy0, vy)
        vx = np.where(paused, vx0, vx)
        hit = hit & ~paused
        miss = miss & ~paused
        if paused.any():
            contact = np.where(paused, yb0 + 1.0, contact)
        self.counter = np.where(miss, self.pause_frames, np.maximum(self.counter - 1, 0))

        # 9 serve: drawn every step, used only by a game that missed now
        u = self.serve_rng.uniform(-1.0, 1.0, self.G)
        sy, sx, svy, svx = _serve(u)
        yb = np.where(miss, sy, yb)
        xb = np.where(miss, sx, xb)
        vy = np.where(miss, svy, vy)
        vx = np.where(miss, svx, vx)

        self.yp, self.yb, self.xb, self.vy, self.vx = yp, yb, xb, vy, vx

        pause_on = self.counter > 0
        junk_shown = pause_on & self.show_junk
        frame = None
        if self.render_on:
            # 10 render; the junk is drawn every step from its own generator
            bits = self.junk_rng.bytes(self.G * SIDE * SIDE // 8)
            junk = np.unpackbits(np.frombuffer(bits, dtype=np.uint8)).reshape(self.G, SIDE, SIDE)
            frame = self._render(None)
            if junk_shown.any():
                frame[junk_shown] = junk[junk_shown].astype(np.float32)

        info = {
            "a": a.copy(),
            "hit": hit,
            "miss": miss,
            "junk": junk_shown,
            "paused": pause_on,
            "yp": yp.copy(),
            "yb": yb.copy(),
            "xb": xb.copy(),
            "contact": contact,
            "approach": (vx < 0.0) & (xb < CENTRE) & ~pause_on,
            "dist": (yb + 1.0) - (yp + 4.0),
        }
        return frame, info

    # ----------------------------------------------------------------- screen
    def _render(self, _unused) -> np.ndarray:
        G = self.G
        frame = np.zeros((G, SIDE, SIDE), dtype=np.float32)
        if self.screen == "pixels":
            rp = np.rint(self.yp).astype(np.int64)
            prow = (_ROWS[None, :] >= rp[:, None]) & (_ROWS[None, :] < rp[:, None] + PADDLE_H)
            frame[:, :, 0:2] = prow[:, :, None]
            if not self.hidden:
                rb = np.clip(np.rint(self.yb).astype(np.int64), 0, SIDE - BALL)
                cb = np.clip(np.rint(self.xb).astype(np.int64), 0, SIDE - BALL)
                brow = (_ROWS[None, :] >= rb[:, None]) & (_ROWS[None, :] < rb[:, None] + BALL)
                bcol = (_ROWS[None, :] >= cb[:, None]) & (_ROWS[None, :] < cb[:, None] + BALL)
                frame = np.maximum(frame, (brow[:, :, None] & bcol[:, None, :]).astype(np.float32))
        else:  # bars
            if not self.hidden:
                d = (self.yb + 1.0) - (self.yp + 4.0)
                k = (DISH_EDGES[None, :] <= d[:, None]).sum(axis=1)
                bright = 0.1 + 0.9 * np.clip(1.0 - self.xb / BALL_MAX, 0.0, 1.0)
                lo = 2 + 10 * k
                rows = (_ROWS[None, :] >= lo[:, None]) & (_ROWS[None, :] < lo[:, None] + 10)
                frame[:] = (rows * bright[:, None]).astype(np.float32)[:, :, None]
        return frame
