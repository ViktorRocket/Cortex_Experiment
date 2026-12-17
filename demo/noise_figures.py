"""Still figures of what the junk does, averaged over many events so the curves are smooth.

    .venv/Scripts/python.exe demo/noise_figures.py            # records once (GPU, about 5 min), then plots
    .venv/Scripts/python.exe demo/noise_figures.py --replot   # plots again from the cached recording

Writes three images to docs/media/:
  noise_groups.png    activity of every group around a hit and a miss, frozen modules;
  noise_drive.png     the drive R and its two parts, curiosity C and predictability P, same events;
  noise_training.png  R around a hit and a miss in training over 400-500k, bars and pixels: the
                      window the junk-aversion marks R1.4 and R2.2 judge.

Frozen part: the R1 checkpoint at 500k, loaded as in the frozen test (learning off), all 4 modules,
on 3 serve streams used neither in training nor in the frozen test (env seeds 2026-2028), 8,000
steps each; every (stream) starts from the checkpoint afresh.

Units, as in the junk-aversion measure (spec 6.3):
  activity of a cell = mean |z| of its 16 output lines, z against that line's mean and SD over calm
  steps (60 or more steps after the most recent miss); a group's curve is its cells' mean activity
  minus the group's calm mean. R, C and P are in SD of calm play.
Bands are 95% confidence intervals of the mean over events. Descriptive and post hoc: these figures
were made after the runs; the marks are in reports/.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HEAVY_ROOT = Path(os.environ.get("CORTEX_HEAVY_ROOT", r"D:\work_stuff\Cortex_Expperiment_2_heavy_stuff\clean_rework"))
OUT = ROOT / "docs" / "media"
SPS = 20
PRE, POST = 40, 80                       # frozen windows: -2 s to +4 s of game time
GROUPS = [("P1 see", 0, 169, "P"), ("P2 see", 169, 205, "P"), ("P3 see", 205, 214, "P"),
          ("F predict", 214, 294, "F"), ("V forecast", 294, 310, "V"), ("A act", 310, 342, "A")]
BG, PANEL, INK, INK2, MUTED, DIM = "#111317", "#171a1f", "#f0efec", "#c3c2b7", "#898781", "#2c2c2a"
ROLE = {"P": "#3987e5", "F": "#e8693a", "V": "#1fae7c", "A": "#e0a000"}
HIT, LOST = "#62d394", "#e05050"


def since_last_miss(miss: np.ndarray) -> np.ndarray:
    since, last = np.empty(len(miss)), -10 ** 9
    for i, m in enumerate(miss):
        if m:
            last = i
        since[i] = i - last
    return since


def after_a_miss(hit: np.ndarray, miss: np.ndarray, keep=None) -> tuple[float, float, int]:
    """For misses (rows `keep`, if given): the share whose next arrival is also a miss, its median delay in s, n."""
    again, delay = [], []
    for j in range(hit.shape[1]):
        ev = np.flatnonzero(hit[:, j] | miss[:, j])
        mv = np.flatnonzero(miss[:, j] & (True if keep is None else keep))
        nxt = np.searchsorted(ev, mv, side="right")
        ok = nxt < len(ev)
        n = ev[nxt[ok]]
        again.append(miss[n, j])
        delay.append((n - mv[ok]) / SPS)
    again, delay = np.concatenate(again), np.concatenate(delay)
    return float(again.mean()), float(np.median(delay[again])), int(len(again))


def footnote(fig, text):
    fig.text(0.02, 0.025, text, fontsize=10.5, color=MUTED, va="bottom")


def hump_note(missed, delay, what="hump"):
    return (f"The later {what} after a miss is the next serve. The ball is re-served at once and reaches the paddle "
            f"about {delay:.1f} s later; {missed}, and their noise shows up here.\nAfter a hit the next arrival is more than 4 s away. "
            f"Descriptive, post hoc: these figures were made after the runs were judged.")


def windows(x: np.ndarray, events: np.ndarray, pre: int, post: int) -> np.ndarray:
    ev = events[(events - pre >= 0) & (events + post < len(x))]
    return np.stack([x[e - pre:e + post + 1] for e in ev]) if len(ev) else np.zeros((0, pre + post + 1) + x.shape[1:])


# ---------------------------------------------------------------- frozen recording (GPU)
def record_frozen(run: str, step: int, seeds, steps: int, cache: Path) -> None:
    import torch
    from cortex.config import Config
    from cortex.env.pong import Pong
    from cortex.module.agent import Cortex
    from cortex.seeding import env_seed
    from cortex.torch_setup import setup_torch

    setup_torch(2)
    ck = torch.load(HEAVY_ROOT / "runs" / run / "checkpoints" / f"ck_{step:07d}.pt", map_location="cuda",
                    weights_only=False)
    cfg = Config(**ck["module"]["config"])
    m = Cortex(cfg)
    lay = m.layout
    regions = ("drivers", "fcom", "vcom", "acom")
    n_lines = sum(lay.sizes[r] for r in regions)
    I = cfg.modules
    hits, misses, ev_hit, ev_miss = [], [], [], []
    tmp = cache.parent / (cache.stem + "_lines.npy")
    for seed in seeds:
        m.load_state_dict(ck["module"])
        m.learning = False
        env = Pong(I, env_seed(seed), screen=cfg.screen, hidden=False, pause_frames=cfg.pause_frames,
                   show_junk=cfg.show_junk)
        m.reset(env.reset())
        t = int(ck["t"])
        L = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=(steps, I, n_lines))
        drive = np.zeros((steps, I, 3), np.float32)
        hit = np.zeros((steps, I), bool)
        miss = np.zeros((steps, I), bool)
        t0 = time.time()
        for i in range(steps):
            t += 1
            a = m.act(t)
            x, info = env.step(a)
            log = m.learn(t, x, a)
            L[i] = torch.cat([m.S.write[:, lay.sl(r)] for r in regions], dim=1).cpu().numpy()
            drive[i] = np.stack([log["R"], log["C"], log["P"]], axis=1)
            hit[i], miss[i] = info["hit"], info["miss"]
        L.flush()
        ev_hit.append(hit)
        ev_miss.append(miss)
        print(f"  seed {seed}: {steps:,} steps in {time.time() - t0:.0f} s; hits {hit.sum(0)}, misses {miss.sum(0)}",
              flush=True)
        for j in range(I):
            lines = np.asarray(L[:, j], dtype=np.float32).reshape(steps, -1, cfg.axon)
            calm = since_last_miss(miss[:, j]) >= 60
            mu, sd = lines[calm].mean(0), lines[calm].std(0) + 1e-6
            act = np.abs((lines - mu) / sd).mean(2)                                    # (T, 342)
            g = np.stack([act[:, a:b].mean(1) for _, a, b, _ in GROUPS], axis=1)
            g = g - g[calm].mean(0)
            d = drive[:, j]
            d = (d - d[calm].mean(0)) / (d[calm].std(0) + 1e-6)
            series = np.concatenate([g, d], axis=1)                                    # (T, 6 + 3)
            hits.append(windows(series, np.flatnonzero(hit[:, j]), PRE, POST))
            misses.append(windows(series, np.flatnonzero(miss[:, j]), PRE, POST))
        del L
    tmp.unlink(missing_ok=True)
    np.savez_compressed(cache, hit=np.concatenate(hits), miss=np.concatenate(misses),
                        ev_hit=np.stack(ev_hit), ev_miss=np.stack(ev_miss),
                        meta=json.dumps({"run": run, "step": step, "seeds": list(seeds), "steps": steps, "modules": I}))


# ---------------------------------------------------------------- training trace (CPU)
def training_windows(run: str, t_from=400_001, t_to=500_000, pre=20, post=80):
    from cortex.harness.trace import load_trace
    tr = load_trace(HEAVY_ROOT / "runs" / run / "trace", fields=("R",), game_fields=("hit", "miss"), t_max=t_to)
    steps, R = tr["steps"], tr["R"]
    hit, miss = tr["hit"] > 0.5, tr["miss"] > 0.5
    inwin = (steps >= t_from) & (steps <= t_to)
    per_mod = []
    for j in range(R.shape[1]):
        calm = since_last_miss(miss[:, j]) >= 60
        z = np.full(len(R), np.nan)
        for lo in range(t_from, t_to + 1, 5_000):        # z within each 5,000-step block, as the measure does
            blk = (steps >= lo) & (steps < lo + 5_000)
            c = blk & calm
            z[blk] = (R[blk, j] - R[c, j].mean()) / R[c, j].std()
        z[~inwin] = np.nan
        eh = np.flatnonzero(hit[:, j] & inwin)
        em = np.flatnonzero(miss[:, j] & inwin)
        wh, wm = windows(z, eh, pre, post), windows(z, em, pre, post)
        per_mod.append((wh[~np.isnan(wh).any(1)], wm[~np.isnan(wm).any(1)]))
    return np.arange(-pre, post + 1) / SPS, per_mod, after_a_miss(hit, miss, keep=inwin)


# ---------------------------------------------------------------- plotting
def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import logging
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": DIM, "font.size": 11,
                         "figure.facecolor": BG, "axes.facecolor": PANEL})
    return plt


def band(ax, xs, w, color, label=None, lw=2.2):
    mean = w.mean(0)
    ci = 1.96 * w.std(0, ddof=1) / np.sqrt(len(w))
    ax.fill_between(xs, mean - ci, mean + ci, color=color, alpha=0.25, linewidth=0)
    ax.plot(xs, mean, color=color, lw=lw, label=label)


def panel(ax, title, color, junk=(0, 1)):
    ax.axvspan(*junk, color=LOST, alpha=0.10, linewidth=0)
    ax.axvline(0, color=MUTED, lw=1)
    ax.axhline(0, color=DIM, lw=1)
    ax.grid(color=DIM, lw=0.6)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, loc="left", color=color, fontsize=14, fontweight="bold")


def header(fig, title, sub):
    h = fig.get_figheight()
    fig.text(0.02, 1 - 0.3 / h, title, fontsize=19, fontweight="bold", color=INK, va="top")
    fig.text(0.02, 1 - 0.82 / h, sub, fontsize=11.5, color=INK2, va="top")


def down(fig, inches):
    """Figure fraction `inches` below the top edge."""
    return 1 - inches / fig.get_figheight()


def layout(fig, **kw):
    """Header above 1.8 in from the top, a two-line footnote below 1.3 in from the bottom."""
    fig.subplots_adjust(left=0.06, right=0.985, top=down(fig, 1.8), bottom=1.3 / fig.get_figheight(), **kw)


def legend(fig, nh, nm, y=None):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig.legend(handles=[Line2D([], [], color=HIT, lw=2.5, label=f"after a hit (n {nh:,})"),
                        Line2D([], [], color=LOST, lw=2.5, label=f"after a miss (n {nm:,})"),
                        Patch(color=LOST, alpha=0.25, label="noise on its screen (misses only)")],
               loc="upper right", bbox_to_anchor=(0.985, down(fig, 1.1) if y is None else y), ncol=3, frameon=False, fontsize=11,
               labelcolor=INK2)


def plot_frozen(plt, cache: Path) -> None:
    z = np.load(cache)
    meta = json.loads(str(z["meta"]))
    H, M = z["hit"], z["miss"]
    xs = np.arange(-PRE, POST + 1) / SPS
    streams = len(meta["seeds"])
    where = (f"{meta['modules']} frozen modules of {meta['run'].split('_')[0]} at {meta['step'] // 1000}k, "
             f"{streams} serve streams they never saw (env seeds {meta['seeds'][0]}-{meta['seeds'][-1]}), "
             f"{meta['steps'] * streams // SPS:,} s of game time per module. Bands: 95% CI of the mean.")

    share, delay, _ = after_a_miss(z["ev_hit"].reshape(-1, meta["modules"]), z["ev_miss"].reshape(-1, meta["modules"]))
    missed = f"{share:.0%} of those arrivals are missed as well"

    fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharex=True)
    layout(fig, hspace=0.32, wspace=0.18)
    header(fig, "What the noise does: every group's activity around a hit and a miss", where)
    legend(fig, len(H), len(M))
    footnote(fig, hump_note(missed, delay))
    for k, (ax, (name, _, _, r)) in enumerate(zip(axes.flat, GROUPS)):
        panel(ax, name, ROLE[r])
        band(ax, xs, H[:, :, k], HIT)
        band(ax, xs, M[:, :, k], LOST)
        if k % 3 == 0:
            ax.set_ylabel("activity above calm (SD)")
    for ax in axes[1]:
        ax.set_xlabel("seconds from the ball reaching the paddle (game time)")
    fig.savefig(OUT / "noise_groups.png", dpi=110)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(16, 6), sharex=True)
    layout(fig, wspace=0.18)
    header(fig, "The drive during the noise: R = (1 − λ)·curiosity + λ·predictability", where)
    legend(fig, len(H), len(M))
    footnote(fig, hump_note(missed, delay, "dip in R and P"))
    for k, (ax, name) in enumerate(zip(axes, ("drive R", "curiosity C", "predictability P"))):
        panel(ax, name, INK)
        band(ax, xs, H[:, :, 6 + k], HIT)
        band(ax, xs, M[:, :, 6 + k], LOST)
        ax.set_xlabel("seconds from the ball reaching the paddle (game time)")
        if k == 0:
            ax.set_ylabel("SD of calm play")
    fig.savefig(OUT / "noise_drive.png", dpi=110)
    plt.close(fig)


def plot_training(plt) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), sharey=True)
    layout(fig, wspace=0.08)
    header(fig, "Junk aversion as the marks judge it: R in training around a hit and a miss, 400–500k",
           "Each module's mean (thin) and all 4 pooled (thick, 95% CI band). The judged window is the 20 steps "
           "from the event (lag 0-19, shaded); the marks need miss minus hit below −1 SD.")
    notes, delays = [], []
    for ax, (run, mark, label) in zip(axes, (("R1_bars", "R1", "bars (precooked)"),
                                             ("R2_pixels", "R2", "pixels (raw)"))):
        xs, per, (share, delay, _) = training_windows(run)
        notes.append(f"{share:.0%} on {label.split()[0]}")
        delays.append(delay)
        rep = json.loads((ROOT / "reports" / f"{run}_500000_judgement.json").read_text(encoding="utf-8"))
        av = rep["aversion_judged"]
        panel(ax, f"{mark}: {label}", INK, junk=(0, 1))
        for h, m in per:
            ax.plot(xs, h.mean(0), color=HIT, lw=0.9, alpha=0.6)
            ax.plot(xs, m.mean(0), color=LOST, lw=0.9, alpha=0.6)
        Hh = np.concatenate([h for h, _ in per])
        Mm = np.concatenate([m for _, m in per])
        band(ax, xs, Hh, HIT, lw=2.6)
        band(ax, xs, Mm, LOST, lw=2.6)
        ax.text(0.99, 0.05, "judged aversion per module: " + ", ".join(f"{v:.1f}" for v in av) + " SD",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=11, color=INK2)
        ax.text(0.99, 0.13, f"hits n {len(Hh):,}   misses n {len(Mm):,}", transform=ax.transAxes, ha="right",
                va="bottom", fontsize=11, color=MUTED)
        ax.set_xlabel("seconds from the ball reaching the paddle (game time)")
    axes[0].set_ylabel("R, SD of calm play")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig.legend(handles=[Line2D([], [], color=HIT, lw=2.5, label="after a hit"),
                        Line2D([], [], color=LOST, lw=2.5, label="after a miss"),
                        Patch(color=LOST, alpha=0.25, label="noise on its screen = the judged window")],
               loc="upper right", bbox_to_anchor=(0.985, down(fig, 1.1)), ncol=3, frameon=False, fontsize=11,
               labelcolor=INK2)
    footnote(fig, hump_note("of those arrivals, " + " and ".join(notes) + " are missed as well (training 400–500k)",
                            float(np.median(delays)), "dip").replace(
        " these figures were", " this figure was"))
    fig.savefig(OUT / "noise_training.png", dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="R1_bars")
    ap.add_argument("--ckpt-step", type=int, default=500_000)
    ap.add_argument("--seeds", type=int, nargs="*", default=[2026, 2027, 2028])
    ap.add_argument("--steps", type=int, default=8_000)
    ap.add_argument("--replot", action="store_true", help="only plot, from the cached recording")
    args = ap.parse_args()
    cache = HEAVY_ROOT / "demo" / f"noise_frozen_{args.run}_{args.ckpt_step}.npz"
    cache.parent.mkdir(parents=True, exist_ok=True)
    if not args.replot or not cache.exists():
        print(f"recording {args.run} at {args.ckpt_step:,}, seeds {args.seeds}, {args.steps:,} steps each")
        record_frozen(args.run, args.ckpt_step, args.seeds, args.steps, cache)
    OUT.mkdir(parents=True, exist_ok=True)
    plt = style()
    plot_frozen(plt, cache)
    plot_training(plt)
    print("figures -> " + ", ".join(str(OUT / n) for n in ("noise_groups.png", "noise_drive.png",
                                                            "noise_training.png")))


if __name__ == "__main__":
    main()
