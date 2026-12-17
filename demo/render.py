"""Render the demo video from a recording made by demo/record.py.

    python demo/render.py                              # -> docs/media/pong_cells_bars.mp4 and .gif
    python demo/render.py --preview 4 12 30 72 82      # stills at these video seconds, fast

Needs numpy, matplotlib and ffmpeg: on PATH, from the imageio-ffmpeg package, or named by the
FFMPEG environment variable. It imports neither torch nor the module. Everything it draws was
recorded from the frozen module and the game by demo/record.py.

The video, 1920 x 1080 at 40 frames per second, one game step per frame (2x game speed):
  0-8 s    what you are looking at;
  8-68 s   120 s of game time: the game, the vote, the com string, every cell, one A cell,
           ball and paddle, and the drive R;
  68-79 s  the module's frozen-test score, and each group's activity around a hit and a miss;
  79-86 s  how the module and the clip were chosen (by rule, not by eye).
The look follows the development animation of the original repository: a dark ground, one
colour per role, eased fades.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HEAVY_ROOT = Path(os.environ.get("CORTEX_HEAVY_ROOT", r"D:\work_stuff\Cortex_Expperiment_2_heavy_stuff\clean_rework"))
REPO_URL = "github.com/ViktorRocket/Cortex_Experiment"

W, H, FPS = 1920, 1080, 40
SPS = 20                    # game steps per second of game time (the junk lasts 20 steps = 1 s)
HIST = 400                  # the scrolling panels show the last 20 s of game time
CLIP = 2400                 # 120 s of game time = 60 s of video
T_TITLE, T_DASH, T_FROZEN, T_CHOICE, T_END = 0.0, 8.0, 68.0, 79.0, 86.0

BG, PANEL, INK, INK2, MUTED, DIM = "#111317", "#171a1f", "#f0efec", "#c3c2b7", "#898781", "#2c2c2a"
ROLE = {"P": "#3987e5", "F": "#e8693a", "V": "#1fae7c", "A": "#e0a000"}
HIT, LOST, LINK = "#62d394", "#e05050", "#86b6ef"
GROUPS = [("P1 see", 169, "P"), ("P2 see", 36, "P"), ("P3 see", 9, "P"), ("F predict", 80, "F"),
          ("V forecast", 16, "V"), ("A act", 32, "A")]
ROTATING = [
    "The lit band is where the ball is relative to the paddle. The P1 rows follow the band; the paddle follows the ball.",
    "Each cell writes 16 numbers to the shared string and reads others' numbers from it. That is all the wiring.",
    "F cells predict the P cells' next output. Their disagreement and their error make the drive R.",
    "V cells forecast the drive; A cells vote on the button. Both learned from R, a signal the module makes itself.",
    "Learning is off. All of this is the frozen module's own activity, on a serve stream it has never seen.",
]
MISS_CAPS = [
    "Miss: for 1 s its screen is pure noise. Every group's activity jumps and its drive falls. Nothing else tells it.",
    "Another miss: 1 s of noise, activity jumps everywhere, the drive drops. No score is kept anywhere inside.",
]


# ---------------------------------------------------------------- easing (from the development animation)
def clip01(x):
    return min(max(x, 0.0), 1.0)


def ramp(t, a, b):
    """Smoothstep from 0 at a to 1 at b."""
    x = clip01((t - a) / max(b - a, 1e-9))
    return x * x * (3 - 2 * x)


def pop(t, a, b):
    """Ease-out with a little overshoot, for things appearing."""
    x = clip01((t - a) / max(b - a, 1e-9))
    c = 1.70158
    return 1 + (c + 1) * (x - 1) ** 3 + c * (x - 1) ** 2 if x > 0 else 0.0


# ---------------------------------------------------------------- the recording
class Rec:
    def __init__(self, d: Path):
        self.dir = d
        self.meta = meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        self.S = S = np.load(d / "string.npy", mmap_mode="r")
        arr = np.load(d / "arrays.npz")
        self.T = T = meta["steps"]
        st, sz, axon = meta["starts"], meta["sizes"], meta["axon"]

        def reg(n):
            return np.asarray(S[:, st[n]:st[n] + sz[n]], dtype=np.float32)

        self.retina_sl = slice(st["retina"], st["retina"] + sz["retina"])
        self.hit, self.miss, self.junk, self.paused = (arr[k] > 0.5 for k in ("hit", "miss", "junk", "paused"))
        self.a = arr["a"].astype(int)
        self.yp, self.yb, self.xb, self.probs = arr["yp"], arr["yb"], arr["xb"], arr["probs"]
        since, last = np.empty(T), -10 ** 9
        for i in range(T):
            if self.miss[i]:
                last = i
            since[i] = i - last
        self.calm = calm = (since >= 60) & ~self.junk           # as in the junk-aversion measure (6.3)
        # activity of a cell: mean |z| of its 16 output lines, z against the line's calm-time mean and SD
        lines = np.concatenate([reg(n).reshape(T, -1, axon) for n in ("drivers", "fcom", "vcom", "acom")], axis=1)
        mu, sd = lines[calm].mean(0), lines[calm].std(0) + 1e-6
        self.act = np.abs((lines - mu) / sd).mean(2).astype(np.float32)          # (T, 342)
        del lines

        def z(x):
            return ((x - x[calm].mean(0)) / (x[calm].std(0) + 1e-6)).astype(np.float32)

        nA, nb = meta["cells"]["A"], meta["n_buttons"]
        logits = reg("outputs").reshape(T, nA, nb)
        self.chem = z(reg("chemicals"))
        self.votes = z(reg("outputs")).reshape(T, nA, nb)
        self.values = z(reg("values"))
        nF, nd = meta["cells"]["F"], meta["f_drivers"]
        self.pred = z(reg("measure").reshape(T, nF, 2 * nd)[:, :, :nd].reshape(T, -1)).reshape(T, nF, nd)
        self.eff = reg("efference")
        self.Rz = z(arr["R"])
        # one A cell: the one whose own vote most often matches the button actually pressed
        agree = (logits.argmax(2) == self.a[:, None]).mean(0)
        self.a_cell = c = int(agree.argmax())
        self.a_agree = float(agree[c])
        X = arr["hA"][:, c].astype(np.float32)
        _, _, vt = np.linalg.svd(X - X.mean(0), full_matrices=False)
        self.a_units = X[:, np.argsort(vt[0])]                                    # sorted by PC1 loading
        rows, roles = [], []
        for _, n, r in GROUPS:
            roles += [r] * n
        self.row_roles = roles

    def choose_clip(self, n=CLIP, hist=HIST):
        """The window of n steps that starts where play resumes after a miss and whose hit rate
        (every arrival) is closest to the whole recording's. Ties go to the earliest."""
        arr = self.hit | self.miss
        r_all = self.hit.sum() / max(arr.sum(), 1)
        cands = [i for i in range(hist, self.T - n + 1) if self.paused[i - 1] and not self.paused[i]]

        def rate(s):
            return self.hit[s:s + n].sum() / max(arr[s:s + n].sum(), 1)

        s0 = min(cands, key=lambda s: (abs(rate(s) - r_all), s))
        return s0, float(rate(s0)), float(r_all)

    def aligned(self, pre=40, post=80):
        """Each group's activity (above its calm mean) and R around every hit and miss of the recording."""
        groups = {"P1 see": slice(0, 169), "F predict": slice(214, 294), "A act": slice(310, 342)}
        out = {}
        for kind, ev in (("hit", self.hit), ("miss", self.miss)):
            idx = [e for e in np.flatnonzero(ev) if e - pre >= 0 and e + post < self.T]
            curves = {}
            for g, s in groups.items():
                m = self.act[:, s].mean(1)
                m = m - m[self.calm].mean()
                curves[g] = np.mean([m[e - pre:e + post + 1] for e in idx], 0)
            curves["drive R"] = np.mean([self.Rz[e - pre:e + post + 1] for e in idx], 0)
            out[kind] = (len(idx), curves)
        return np.arange(-pre, post + 1) / SPS, out


# ---------------------------------------------------------------- drawing helpers
def setup_matplotlib():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    plt.rcParams.update({"font.family": ["Segoe UI", "Segoe UI Symbol", "DejaVu Sans"],
                         "text.color": INK, "axes.edgecolor": DIM})
    return plt


def cmaps():
    from matplotlib.colors import LinearSegmentedColormap
    act = LinearSegmentedColormap.from_list("act", [PANEL, "#3a2330", "#7a2f2a", "#c95a2e", "#f0a35a", "#f6e3c4"])
    div = LinearSegmentedColormap.from_list("div", ["#86b6ef", "#3987e5", "#1d2a3d", PANEL, "#4a2222", LOST, "#f2a0a0"])
    return act, div


class Canvas:
    """A 1920 x 1080 figure addressed in pixels from the top left."""

    def __init__(self, plt):
        self.plt = plt
        self.fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)
        from matplotlib.patches import Rectangle
        self.fade = Rectangle((0, 0), 1, 1, transform=self.fig.transFigure, color=BG, alpha=0.0, zorder=1000)
        self.fig.patches.append(self.fade)

    def ax(self, x, y, w, h, face=PANEL, z=1):
        a = self.fig.add_axes((x / W, 1 - (y + h) / H, w / W, h / H), zorder=z)
        a.set_facecolor(face)
        for s in a.spines.values():
            s.set_visible(False)
        a.set_xticks([])
        a.set_yticks([])
        return a

    def text(self, x, y, s, size=14, color=INK, weight="normal", ha="left", va="center", **kw):
        return self.fig.text(x / W, 1 - y / H, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, **kw)

    def section(self, x, y, title, sub=None):
        t = self.text(x, y, title, size=17, weight="bold")
        if sub:
            r = self.fig.canvas.get_renderer()
            wpx = t.get_window_extent(renderer=r).width
            self.text(x + wpx + 14, y + 1, sub, size=12.5, color=MUTED)
        return t

    def frame(self) -> np.ndarray:
        self.fig.canvas.draw()
        return np.asarray(self.fig.canvas.buffer_rgba())[:, :, :3]


def fade_in_out(t, a, b, d=0.6):
    """1 - overlay alpha: fully visible inside [a + d, b - d]."""
    return ramp(t, a, a + d) * (1 - ramp(t, b - d, b))


# ---------------------------------------------------------------- 0-8 s: what you are looking at
class TitleCard:
    def __init__(self, plt, rec: Rec):
        self.c = c = Canvas(plt)
        k = rec.meta["module"] + 1
        run = rec.meta["run"].split("_")[0]
        self.items = [
            (c.text(W / 2, 330, "A cortical module playing Pong", size=44, weight="bold", ha="center"), 0.3),
            (c.text(W / 2, 410, "It sees DishBrain-style bars: the lit band says where the ball is relative to its "
                    "paddle, and its brightness how near the ball is.", size=19, color=INK2, ha="center"), 1.0),
            (c.text(W / 2, 480, "342 cells, each a small network of 100 units, in four fixed roles: "
                    "see, predict, forecast, act.", size=19, color=INK2, ha="center"), 1.7),
            (c.text(W / 2, 522, "They talk only through one shared string of 22,891 numbers: every cell writes to it "
                    "and reads from it.", size=19, color=INK2, ha="center"), 2.2),
            (c.text(W / 2, 564, "No score and no reward. A miss turns its screen to pure noise for 1 s; "
                    "a hit gives nothing.", size=19, color=INK2, ha="center"), 2.7),
            (c.text(W / 2, 606, "All it learned came from signals it makes itself: how new, how dull and how "
                    "unpredictable its input is.", size=19, color=INK2, ha="center"), 3.2),
            (c.text(W / 2, 690, f"Module {k} of run {run}, after {rec.meta['t']:,} steps of play, now frozen: "
                    "no learning while you watch. Played at 2x speed.", size=15, color=MUTED, ha="center"), 4.0),
            (c.text(W / 2, 722, "Precooked input: the bars hand it the ball's position relative to the paddle, "
                    "as DishBrain's electrodes did.", size=15, color=MUTED, ha="center"), 4.3),
        ]

    def draw(self, t):
        for txt, t0 in self.items:
            txt.set_alpha(ramp(t, t0, t0 + 0.7))
        self.c.fade.set_alpha(1 - fade_in_out(t, T_TITLE, T_DASH, 0.5))
        return self.c


# ---------------------------------------------------------------- 8-68 s: the module at work
class Dashboard:
    def __init__(self, plt, rec: Rec, s0: int):
        from matplotlib.collections import LineCollection
        from matplotlib.patches import Rectangle
        self.rec, self.s0 = rec, s0
        self.c = c = Canvas(plt)
        act_cm, div_cm = cmaps()
        m = rec.meta
        k = m["module"] + 1
        run = m["run"].split("_")[0]
        caption_list(self, rec, s0)

        # header
        c.text(24, 40, "A cortical module playing Pong: it sees DishBrain-style bars", size=27, weight="bold")
        c.text(24, 76, f"Module {k} of {run} after {m['t'] // 1000}k steps, now frozen. 342 cells of 100 units. "
               "No score, no reward: a miss turns its screen to noise for 1 s. Played at 2x speed.",
               size=14, color=MUTED)
        c.text(W - 175, 42, "game time", size=14, color=MUTED, ha="right")
        self.t_time = c.text(W - 24, 40, "", size=27, weight="bold", ha="right")
        self.t_count = c.text(W - 24, 76, "", size=15, color=INK2, ha="right")

        # THE GAME
        c.section(24, 100, "THE GAME", "for you; the module never sees this")
        g = c.ax(24, 116, 420, 420)
        g.set_xlim(0, 84)
        g.set_ylim(84, 0)
        g.add_patch(Rectangle((0, 0), 84, 84, fill=False, edgecolor=DIM, lw=2))
        g.plot([42, 42], [0, 84], color=DIM, lw=1, ls=(0, (4, 6)))
        self.g = g
        self.paddle = g.add_patch(Rectangle((0, 0), 2, 8, color=ROLE["A"], zorder=4))
        self.trail = g.scatter(np.zeros(8), np.zeros(8), s=np.linspace(8, 60, 8), color="#ffffff", zorder=3,
                               linewidths=0)
        self.glow = g.scatter([0], [0], s=1100, color="#ffffff", alpha=0.10, zorder=3, linewidths=0)
        self.ball = g.add_patch(Rectangle((0, 0), 2, 2, color="#ffffff", zorder=5))
        self.miss_glow = g.text(42, 22, "MISS", fontsize=74, fontweight="bold", color=LOST, ha="center", va="center",
                                alpha=0, zorder=6)
        self.miss_txt = g.text(42, 22, "MISS", fontsize=70, fontweight="bold", color=LOST, ha="center",
                               va="center", alpha=0, zorder=7)
        self.miss_sub = g.text(42, 33, "its screen is pure noise for 1 s", fontsize=15, color=INK2, ha="center",
                               va="center", alpha=0, zorder=7)
        self.ring = g.scatter([1], [40], s=100, facecolors="none", edgecolors=HIT, linewidths=3, alpha=0, zorder=6)
        self.hit_txt = g.text(7, 40, "hit", fontsize=20, fontweight="bold", color=HIT, va="center", alpha=0, zorder=7)

        # BUTTON VOTE
        c.section(475, 100, "BUTTON VOTE")
        self.vote_rows = [0, 2, 1]                                  # display order: up, stay, down
        names = {0: "↑  up", 2: "•  stay", 1: "↓  down"}
        ys = [160, 202, 244]
        vb = c.ax(585, 142, 230, 120, face=BG)
        vb.set_xlim(0, 1)
        vb.set_ylim(2.5, -0.5)
        vb.barh(range(3), [1, 1, 1], height=0.42, color=DIM)
        self.vbars = vb.barh(range(3), [0, 0, 0], height=0.42, color=INK2)
        self.vpct, self.vmark = [], []
        for y, b in zip(ys, self.vote_rows):
            c.text(475, y, names[b], size=16, color=INK2)
            self.vpct.append(c.text(890, y, "", size=16, color=INK2, ha="right"))
            self.vmark.append(c.text(905, y, "◄", size=16, color=INK, alpha=0))
        c.text(475, 286, "32 actor cells vote; the button is drawn from the vote.", size=12.5, color=MUTED)

        # KEY
        c.section(475, 328, "KEY")
        for j, (r, label) in enumerate((("P", "P cells see (3 sheets)"), ("F", "F cells predict the next moment"),
                                        ("V", "V cells forecast the drive"), ("A", "A cells vote on the button"))):
            c.text(475, 360 + 29 * j, "■", size=16, color=ROLE[r])
            c.text(500, 360 + 29 * j, label, size=14, color=INK2)
        cb = c.ax(475, 470, 160, 14)
        cb.imshow(np.linspace(0, 1, 256)[None, :], cmap=act_cm, aspect="auto")
        c.text(648, 477, "activity: usual → high", size=13, color=INK2)
        c.text(475, 509, "━━", size=14, color=HIT)
        c.text(512, 509, "hit", size=13, color=INK2)
        c.text(570, 509, "━━", size=14, color=LOST)
        c.text(607, 509, "miss: 1 s of noise on its screen", size=13, color=INK2)

        # THE COM STRING
        c.section(24, 560, "THE COM STRING",
                  "one line of 22,891 numbers that every cell reads and writes, laid out by region")
        self.sq = {}
        for j, (name, label, color, grid) in enumerate((("retina", "its input (the screen)", INK2, 84),
                                                         ("P1", "P1: 169 cells", ROLE["P"], 13),
                                                         ("P2", "P2: 36", ROLE["P"], 6),
                                                         ("P3", "P3: 9", ROLE["P"], 3))):
            x = 24 + 222 * j
            c.text(x, 588, label, size=13, color=color)
            a = c.ax(x, 600, 200, 200)
            if name == "retina":
                self.sq[name] = a.imshow(np.zeros((84, 84)), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
            else:
                self.sq[name] = a.imshow(np.zeros((grid, grid)), cmap=act_cm, vmin=0, vmax=3, interpolation="nearest")
        rows2 = [("F", "F outputs (80 cells)", ROLE["F"], 24, 838, 270, 84, (5, 16)),
                 ("V", "V outputs (16)", ROLE["V"], 24, 948, 270, 20, (1, 16)),
                 ("A", "A outputs (32)", ROLE["A"], 24, 1000, 270, 34, (2, 16))]
        for name, label, color, x, y, w, h, shape in rows2:
            c.text(x, y - 13, label, size=12.5, color=color)
            a = c.ax(x, y, w, h)
            self.sq[name] = a.imshow(np.zeros(shape), cmap=act_cm, vmin=0, vmax=3, interpolation="nearest",
                                     aspect="auto")
        c.text(320, 825, "A's 32 vote lines", size=12.5, color=ROLE["A"])
        self.sq["votes"] = c.ax(320, 838, 270, 36).imshow(np.zeros((3, 32)), cmap=div_cm, vmin=-3, vmax=3,
                                                          aspect="auto", interpolation="nearest")
        c.text(320, 893, "V's value lines", size=12.5, color=ROLE["V"])
        self.sq["values"] = c.ax(320, 905, 270, 16).imshow(np.zeros((1, 16)), cmap=div_cm, vmin=-3, vmax=3,
                                                           aspect="auto", interpolation="nearest")
        c.text(320, 940, "core chemicals", size=12.5, color=INK2)
        self.sq["chem"] = c.ax(320, 952, 270, 24).imshow(np.zeros((1, 8)), cmap=div_cm, vmin=-3, vmax=3,
                                                         aspect="auto", interpolation="nearest")
        for j, nm in enumerate(("R", "NORM", "NE", "TEMP", "DA", "ACh", "χ²", "STR")):
            c.text(320 + 270 * (j + 0.5) / 8, 987, nm, size=9.5, color=MUTED, ha="center")
        c.text(320, 1010, "last button", size=12.5, color=INK2)
        self.sq["eff"] = c.ax(420, 1001, 66, 20).imshow(np.zeros((1, 3)), cmap="gray", vmin=0, vmax=1,
                                                        aspect="auto")
        c.text(497, 1011, "↑  ↓  •", size=11, color=MUTED)
        c.text(625, 825, "F's predictions (45% of the string)", size=12.5, color=ROLE["F"])
        self.sq["pred"] = c.ax(625, 838, 285, 196).imshow(np.zeros((80, 64)), cmap=div_cm, vmin=-3, vmax=3,
                                                          aspect="auto", interpolation="nearest")

        # EVERY CELL
        X0, XW = 1040, 856
        c.section(985, 100, "EVERY CELL", "one row per cell: activity of its 16 output lines, last 20 s")
        ra = c.ax(X0, 116, XW, 516)
        self.raster = ra.imshow(np.zeros((342, HIST)), cmap=act_cm, vmin=0, vmax=3, aspect="auto",
                                interpolation="nearest", extent=(-HIST / SPS, 0, 342, 0))
        ra.set_xlim(-HIST / SPS, 0)
        rc = c.ax(1028, 116, 8, 516)
        from matplotlib.colors import to_rgb
        rc.imshow(np.array([[to_rgb(ROLE[r])] for r in rec.row_roles]), aspect="auto", interpolation="nearest")
        top = 0
        for name, n, r in GROUPS:
            yc = 116 + 516 * (top + n / 2) / 342
            word, _, rest = name.partition(" ")
            c.text(1020, yc - (6 if n >= 16 else 0), f"{word} {rest}", size=11.5 if n >= 16 else 10.5,
                   color=INK2, ha="right")
            if n >= 16:
                c.text(1020, yc + 11, f"{n} cells", size=10, color=MUTED, ha="right")
            top += n
        self.ev_axes = [ra]

        # ONE A CELL
        c.section(985, 652, "ONE A CELL", f"its 100 units, sorted by PC1; cell {rec.a_cell + 1} of 32 votes with "
                  f"the pushed button on {rec.a_agree:.0%} of steps")
        aa = c.ax(X0, 666, XW, 108)
        lim = float(np.percentile(np.abs(rec.a_units), 99))
        self.aunits = aa.imshow(np.zeros((rec.a_units.shape[1], HIST)), cmap=div_cm, vmin=-lim, vmax=lim,
                                aspect="auto", interpolation="nearest", extent=(-HIST / SPS, 0, 100, 0))
        aa.set_xlim(-HIST / SPS, 0)
        c.text(1020, 720, "100\nunits", size=11, color=INK2, ha="right")
        self.ev_axes.append(aa)

        # TRACKING
        c.section(985, 796, "TRACKING", "ball (white) and paddle (amber) height; the top of the court at the top")
        ta = c.ax(X0, 810, XW, 92)
        ta.set_xlim(-HIST / SPS, 0)
        ta.set_ylim(84, 0)
        xs = np.arange(-HIST + 1, 1) / SPS
        self.xs = xs
        (self.l_ball,) = ta.plot(xs, np.zeros(HIST), color="#ffffff", lw=1.6)
        (self.l_pad,) = ta.plot(xs, np.zeros(HIST), color=ROLE["A"], lw=2.4)
        self.ev_axes.append(ta)

        # DRIVE R
        c.section(985, 922, "DRIVE R", "the module's own good/bad signal, made inside it (no reward from the game); "
                  "SD of calm play")
        da = c.ax(X0, 936, XW, 96)
        da.set_xlim(-HIST / SPS, 0)
        da.set_ylim(-5, 5)
        da.axhline(0, color=DIM, lw=1)
        (self.l_R,) = da.plot(xs, np.zeros(HIST), color=INK, lw=1.3)
        self.fills = []
        self.da = da
        c.text(1032, 950, "good", size=11, color=HIT, ha="right")
        c.text(1032, 1018, "bad", size=11, color=LOST, ha="right")
        for s in (-20, -15, -10, -5, 0):
            c.text(X0 + XW * (s + 20) / 20, 1046, "now" if s == 0 else f"{s} s", size=11, color=MUTED,
                   ha="center" if -20 < s < 0 else ("left" if s == -20 else "right"))
        self.ev_axes.append(da)

        # event marks on every scrolling panel: hit lines, miss lines, noise spans
        self.ev_lines, self.ev_spans = [], []
        for a in self.ev_axes:
            yl = a.get_ylim()
            lc = LineCollection([], linewidths=1.6, zorder=6)
            a.add_collection(lc)
            self.ev_lines.append((lc, yl))
            spans = [a.add_patch(Rectangle((0, min(yl)), 1, abs(yl[1] - yl[0]), color=LOST, alpha=0.0, zorder=5,
                                           linewidth=0)) for _ in range(8)]
            self.ev_spans.append(spans)

        # caption
        self.cap = c.text(24, 1062, "", size=14.5, color=INK2)

    def draw(self, t):
        rec, c = self.rec, self.c
        f = min(int(round((t - T_DASH) * FPS)), CLIP - 1)
        i = self.s0 + f
        lo = i - HIST + 1
        # header
        self.t_time.set_text(f"{f / SPS:5.1f} s")
        hits, misses = int(rec.hit[self.s0:i + 1].sum()), int(rec.miss[self.s0:i + 1].sum())
        self.t_count.set_text(f"{hits} hit{'s' if hits != 1 else ''}, {misses} miss{'es' if misses != 1 else ''}")
        # the game
        junk = bool(rec.junk[i])
        yb, xb, yp = float(rec.yb[i]), float(rec.xb[i]), float(rec.yp[i])
        self.paddle.set_y(yp)
        self.ball.set_xy((xb, yb))
        self.ball.set_alpha(0.35 if junk else 1.0)
        tr = np.arange(i - 7, i + 1)
        ok = ~rec.junk[tr] & (np.abs(np.diff(np.r_[rec.xb[tr[0]], rec.xb[tr]])) < 6)
        self.trail.set_offsets(np.c_[rec.xb[tr] + 1, rec.yb[tr] + 1])
        self.trail.set_alpha(None)
        cols = np.zeros((8, 4))
        cols[:, :3] = 1
        cols[:, 3] = np.linspace(0.04, 0.35, 8) * ok
        self.trail.set_facecolors(cols)
        self.glow.set_offsets([[xb + 1, yb + 1]])
        self.glow.set_alpha(0.04 if junk else 0.10)
        past = np.flatnonzero(rec.miss[max(lo, 0):i + 1])
        age = (HIST - 1 - past[-1]) if len(past) else 10 ** 6
        vis = (1.0 if age < 20 else 1 - ramp(age, 20, 34)) if age < 40 else 0.0
        size = 70 * (0.55 + 0.45 * pop(age, 0, 9))
        self.miss_txt.set_alpha(vis)
        self.miss_txt.set_fontsize(size)
        self.miss_glow.set_alpha(0.25 * vis)
        self.miss_glow.set_fontsize(size * 1.08)
        self.miss_sub.set_alpha(vis)
        hp = np.flatnonzero(rec.hit[max(lo, 0):i + 1])
        hage = (HIST - 1 - hp[-1]) if len(hp) else 10 ** 6
        if hage < 24:
            e = lo + hp[-1]
            yc = float(rec.yb[e]) + 1
            self.ring.set_offsets([[1.5, yc]])
            self.ring.set_sizes([(12 + 9 * hage) ** 2])
            self.ring.set_alpha(1 - hage / 24)
            self.hit_txt.set_position((10, yc - 8 if yc > 12 else yc + 8))
            self.hit_txt.set_alpha(clip01(pop(hage, 0, 6)) * (1 - ramp(hage, 14, 24)))
        else:
            self.ring.set_alpha(0)
            self.hit_txt.set_alpha(0)
        # vote
        p = rec.probs[i]
        for j, b in enumerate(self.vote_rows):
            chosen = b == rec.a[i]
            self.vbars[j].set_width(float(p[b]))
            self.vbars[j].set_color(INK if chosen else "#6b6a65")
            self.vpct[j].set_text(f"{p[b]:.0%}")
            self.vpct[j].set_color(INK if chosen else MUTED)
            self.vmark[j].set_alpha(1.0 if chosen else 0.0)
        # the string
        a = rec.act[i]
        self.sq["retina"].set_data(np.asarray(rec.S[i, rec.retina_sl], dtype=np.float32).reshape(84, 84))
        self.sq["P1"].set_data(a[0:169].reshape(13, 13))
        self.sq["P2"].set_data(a[169:205].reshape(6, 6))
        self.sq["P3"].set_data(a[205:214].reshape(3, 3))
        self.sq["F"].set_data(a[214:294].reshape(16, 5).T)
        self.sq["V"].set_data(a[294:310].reshape(1, 16))
        self.sq["A"].set_data(a[310:342].reshape(2, 16))
        self.sq["votes"].set_data(rec.votes[i].T)
        self.sq["values"].set_data(rec.values[i][None, :])
        self.sq["chem"].set_data(rec.chem[i][None, :])
        self.sq["eff"].set_data(rec.eff[i][None, :])
        self.sq["pred"].set_data(rec.pred[i])
        # scrolling panels
        self.raster.set_data(rec.act[lo:i + 1].T)
        self.aunits.set_data(rec.a_units[lo:i + 1].T)
        self.l_ball.set_ydata(rec.yb[lo:i + 1] + 1)
        self.l_pad.set_ydata(rec.yp[lo:i + 1] + 4)
        r = np.clip(rec.Rz[lo:i + 1], -5, 5)
        self.l_R.set_ydata(r)
        for fl in self.fills:
            fl.remove()
        self.fills = [self.da.fill_between(self.xs, 0, r, where=r > 0, color=HIT, alpha=0.35, linewidth=0),
                      self.da.fill_between(self.xs, 0, r, where=r < 0, color=LOST, alpha=0.35, linewidth=0)]
        hits_x = (np.flatnonzero(rec.hit[lo:i + 1]) - (HIST - 1)) / SPS
        miss_x = (np.flatnonzero(rec.miss[lo:i + 1]) - (HIST - 1)) / SPS
        for (lc, yl), spans in zip(self.ev_lines, self.ev_spans):
            segs = [[(x, yl[0]), (x, yl[1])] for x in hits_x] + [[(x, yl[0]), (x, yl[1])] for x in miss_x]
            lc.set_segments(segs)
            lc.set_color([HIT] * len(hits_x) + [LOST] * len(miss_x))
            for j, sp in enumerate(spans):
                if j < len(miss_x):
                    sp.set_x(miss_x[j])
                    sp.set_width(1.0)
                    sp.set_alpha(0.16)
                else:
                    sp.set_alpha(0.0)
        # caption
        txt, al = None, 0.0
        for f0, f1, s in self.captions:
            if f0 <= f < f1:
                txt, al = s, ramp(f, f0, f0 + 10) * (1 - ramp(f, f1 - 10, f1))
                break
        self.cap.set_text(txt or "")
        self.cap.set_alpha(al)
        self.c.fade.set_alpha(1 - fade_in_out(t, T_DASH, T_FROZEN, 0.5))
        return c


def caption_list(dash, rec: Rec, s0: int):
    """Bottom captions: a miss gets its own caption; otherwise explanations take turns."""
    misses = list(np.flatnonzero(rec.miss[s0:s0 + CLIP]))
    out, f, ri, km, mi = [], 0, 0, 0, 0
    while f < CLIP:
        nxt = misses[mi] if mi < len(misses) else CLIP
        if f >= nxt:
            end = min(f + 150, CLIP)
            out.append((f, end, MISS_CAPS[min(km, 1)]))
            km += 1
            while mi < len(misses) and misses[mi] < end:
                mi += 1
            f = end
            continue
        end = min(f + 220, nxt, CLIP)
        if end - f >= 70:
            out.append((f, end, ROTATING[ri % len(ROTATING)]))
            ri += 1
        f = end
    dash.captions = out


# ---------------------------------------------------------------- 68-79 s: the frozen-test score
class FrozenCard:
    def __init__(self, plt, rec: Rec):
        from matplotlib.ticker import MaxNLocator
        self.c = c = Canvas(plt)
        sc = rec.meta.get("score") or {}
        k = rec.meta["module"] + 1
        self.title = c.text(W / 2, 250, f"Frozen test: {sc.get('shown', float('nan')):.1%} of new serves returned",
                            size=40, weight="bold", ha="center")
        die = sc.get("die")
        self.sub = c.text(W / 2, 318, f"Module {k}: n {sc.get('n_shown', 0):,} new serves on 3 held-out serve streams. "
                          + (f"A fair die returns {die:.0%}; " if die else "")
                          + f"the best parked paddle {sc.get('best_parked', float('nan')):.0%}.",
                          size=21, color=INK2, ha="center")
        self.exp = [c.text(W / 2, 398, "Each group's activity around the moment the ball reaches the paddle, averaged "
                           f"over the {rec.T // SPS} s recording:", size=17, color=INK2, ha="center"),
                    c.text(W / 2, 430, "what this model predicts a recording aligned the same way would show.",
                           size=17, color=INK2, ha="center")]
        xs, al = rec.aligned()
        (nh, ch), (nm, cm) = al["hit"], al["miss"]
        self.legend = [c.text(W / 2 - 260, 488, "━━", size=15, color=HIT, ha="right"),
                       c.text(W / 2 - 250, 488, f"hit (n {nh})", size=15, color=INK2),
                       c.text(W / 2 - 80, 488, "━━", size=15, color=LOST, ha="right"),
                       c.text(W / 2 - 70, 488, f"miss (n {nm})", size=15, color=INK2),
                       c.text(W / 2 + 95, 488, "■", size=15, color="#4a2222", ha="right"),
                       c.text(W / 2 + 105, 488, "noise on its screen (misses only)", size=15, color=INK2)]
        self.lines, self.axes = [], []
        x0, pw, gap = 190, 330, 70
        for j, name in enumerate(("P1 see", "F predict", "A act", "drive R")):
            a = c.ax(x0 + j * (pw + gap), 560, pw, 300)
            a.axvspan(0, 1, color=LOST, alpha=0.13, linewidth=0)
            a.axvline(0, color=MUTED, lw=1)
            a.axhline(0, color=DIM, lw=1)
            lo = min(ch[name].min(), cm[name].min())
            hi = max(ch[name].max(), cm[name].max())
            a.set_xlim(xs[0], xs[-1])
            a.set_ylim(lo - 0.08 * (hi - lo), hi + 0.12 * (hi - lo))
            a.tick_params(colors=MUTED, labelsize=11)
            a.set_xticks([-2, -1, 0, 1, 2, 3, 4])
            a.yaxis.set_major_locator(MaxNLocator(4))
            a.grid(color=DIM, lw=0.6)
            a.set_title(name, loc="left", color=INK, fontsize=16, fontweight="bold")
            if j == 0:
                a.set_ylabel("SD above usual", color=MUTED, fontsize=12)
            if j == 3:
                a.set_ylabel("R, SD of calm play", color=MUTED, fontsize=12)
            (lh,) = a.plot([], [], color=HIT, lw=2.4)
            (lm,) = a.plot([], [], color=LOST, lw=2.4)
            self.lines.append((lh, lm, ch[name], cm[name]))
            self.axes.append(a)
        self.xs = xs
        self.xlab = c.text(W / 2, 905, "seconds from the ball reaching the paddle (game time)", size=14, color=MUTED,
                           ha="center")

    def draw(self, t):
        t0 = T_FROZEN
        self.title.set_alpha(ramp(t, t0 + 0.3, t0 + 1.0))
        self.sub.set_alpha(ramp(t, t0 + 0.8, t0 + 1.5))
        for e in self.exp:
            e.set_alpha(ramp(t, t0 + 1.4, t0 + 2.0))
        for e in self.legend:
            e.set_alpha(ramp(t, t0 + 1.8, t0 + 2.4))
        n = int(len(self.xs) * ramp(t, t0 + 2.2, t0 + 5.2))
        for lh, lm, yh, ym in self.lines:
            lh.set_data(self.xs[:n], yh[:n])
            lm.set_data(self.xs[:n], ym[:n])
        self.c.fade.set_alpha(1 - fade_in_out(t, T_FROZEN, T_CHOICE, 0.5))
        return self.c


# ---------------------------------------------------------------- 79-86 s: how it was chosen
class ChoiceCard:
    def __init__(self, plt, rec: Rec, s0: int, r_clip: float, r_all: float):
        self.c = c = Canvas(plt)
        sc = rec.meta.get("score") or {}
        k = rec.meta["module"] + 1
        best = max(sc.get("all_shown", [float("nan")]))
        rule = (f"Module {k} is the one whose frozen-test score is closest to the 4 modules' pooled score "
                f"({sc.get('shown', float('nan')):.1%} against {sc.get('pooled', float('nan')):.1%}; "
                f"the best module scored {best:.1%}).") if sc.get("rule") == "closest to pooled" else \
            f"Module {k} was chosen by hand."
        self.items = [
            (c.text(W / 2, 330, "How this clip was chosen", size=38, weight="bold", ha="center"), 0.2),
            (c.text(W / 2, 410, rule, size=18, color=INK2, ha="center"), 0.6),
            (c.text(W / 2, 452, f"A {rec.T // SPS} s recording on a serve stream used neither in training nor in "
                    f"testing (env seed {rec.meta['env_seed']}).", size=18, color=INK2, ha="center"), 1.0),
            (c.text(W / 2, 486, f"The {CLIP // SPS} s of game time shown ({CLIP // FPS} s of video) start where play "
                    "resumes after a miss, and have the hit rate closest to the whole recording:", size=18,
                    color=INK2, ha="center"), 1.0),
            (c.text(W / 2, 520, f"{r_clip:.0%} here against {r_all:.0%} overall (every ball that reached the paddle, "
                    "not only new serves).", size=18, color=INK2, ha="center"), 1.0),
            (c.text(W / 2, 562, "Chosen by that rule, not by eye.", size=18, color=INK, weight="bold", ha="center"),
             1.6),
            (c.text(W / 2, 632, "Activity = how far a cell's 16 output lines are from their usual values, in SD of "
                    "its own calm-time variation (60 or more steps after a miss).", size=14, color=MUTED,
                    ha="center"), 2.2),
            (c.text(W / 2, 660, "A 'cell' here is a 100-unit network, not one neuron; its units are the rows of the "
                    "ONE A CELL panel.", size=14, color=MUTED, ha="center"), 2.2),
            (c.text(W / 2, 730, REPO_URL, size=24, color=LINK, weight="bold", ha="center"), 3.0),
            (c.text(W / 2, 768, "v0.1: code, spec, and every number behind this video", size=16, color=INK2,
                    ha="center"), 3.2),
        ]

    def draw(self, t):
        for txt, d in self.items:
            txt.set_alpha(ramp(t, T_CHOICE + d, T_CHOICE + d + 0.6))
        self.c.fade.set_alpha(1 - fade_in_out(t, T_CHOICE, T_END, 0.5))
        return self.c


# ---------------------------------------------------------------- output
def find_ffmpeg():
    exe = os.environ.get("FFMPEG") or shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return None


def newest_recording(heavy: Path) -> Path:
    recs = sorted((heavy / "demo").glob("*/meta.json"), key=lambda p: p.stat().st_mtime)
    if not recs:
        raise SystemExit("no recording found; run demo/record.py first")
    return recs[-1].parent


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rec", help="recording folder (default: the newest under <heavy root>/demo)")
    ap.add_argument("--out", default=str(ROOT / "docs" / "media" / "pong_cells_bars.mp4"))
    ap.add_argument("--preview", type=float, nargs="*", help="video seconds to save as stills instead")
    ap.add_argument("--no-gif", action="store_true")
    ap.add_argument("--crf", type=int, default=24)
    args = ap.parse_args()
    rec = Rec(Path(args.rec) if args.rec else newest_recording(HEAVY_ROOT))
    s0, r_clip, r_all = rec.choose_clip()
    print(f"recording {rec.dir.name}: clip starts at step {s0} ({r_clip:.1%} here, {r_all:.1%} overall); "
          f"A cell {rec.a_cell + 1} ({rec.a_agree:.0%} agreement)")
    plt = setup_matplotlib()
    title, dash = TitleCard(plt, rec), Dashboard(plt, rec, s0)
    frozen, choice = FrozenCard(plt, rec), ChoiceCard(plt, rec, s0, r_clip, r_all)

    def scene(t):
        if t < T_DASH:
            return title.draw(t)
        if t < T_FROZEN:
            return dash.draw(t)
        if t < T_CHOICE:
            return frozen.draw(t)
        return choice.draw(t)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.preview:
        for t in args.preview:
            p = out.parent / f"preview_{t:05.1f}.png"
            scene(t).fig.savefig(p, dpi=100, facecolor=BG)
            print(f"still at {t:.1f} s -> {p}")
        return
    exe = find_ffmpeg()
    if exe is None:
        raise SystemExit("no ffmpeg found (PATH, imageio-ffmpeg or the FFMPEG environment variable)")
    cmd = [exe, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS),
           "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", str(args.crf), "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(out)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    n = int(T_END * FPS)
    for fi in range(n):
        proc.stdin.write(scene(fi / FPS).frame().tobytes())
        if fi % (5 * FPS) == 0:
            print(f"  {fi / FPS:4.0f} s / {T_END:.0f} s", flush=True)
    proc.stdin.close()
    proc.wait()
    print(f"video -> {out} ({out.stat().st_size / 1e6:.1f} MB)")
    if not args.no_gif:
        # a 10 s excerpt around the first miss that is at least 6 s into the dashboard, for the README
        misses = [f for f in np.flatnonzero(rec.miss[s0:s0 + CLIP]) if f / FPS >= 6.0]
        start = T_DASH + (misses[0] / FPS - 6.0 if misses else 10.0)
        gif = out.with_suffix(".gif")
        # 800 px, 10 fps, 96 colours, no dither: about 7 MB, under GitHub's 10 MB limit for images shown inline
        vf = ("fps=10,scale=800:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96:stats_mode=diff[p];"
              "[b][p]paletteuse=dither=none:diff_mode=rectangle")
        subprocess.run([exe, "-y", "-loglevel", "error", "-ss", f"{start:.2f}", "-t", "10", "-i", str(out), "-vf", vf,
                        "-loop", "0", str(gif)], check=True)
        print(f"gif -> {gif} ({gif.stat().st_size / 1e6:.1f} MB, from {start:.1f} s)")


if __name__ == "__main__":
    main()
