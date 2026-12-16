"""Training runs (spec 6.1): act -> environment step -> learn, for t = 1, 2, ...

Light outputs (console log, counts, summaries, progress, config) go to the run
folder in the repository; heavy outputs (checkpoints, traces) to the heavy folder.
The module receives only frames and its executed buttons; everything the
environment reports besides the frame goes to these logs and nowhere else.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import yaml

from ..config import Config
from ..env.pong import Pong
from ..module.agent import Cortex
from ..seeding import env_seed
from ..torch_setup import setup_torch
from .aversion import BLOCK, SHIFT, block_summary
from .serves import ServeCounter
from .trace import Trace, chunk_files, chunk_range, load_trace


def _write_retry(path: Path, text: str, tries: int = 5) -> bool:
    """Atomic small-file write; on Windows another process can lock the file (G9)."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    for i in range(tries):
        try:
            tmp.write_text(text)
            os.replace(tmp, path)
            return True
        except OSError:
            time.sleep(0.2 * (2 ** i))
    return False


def _append_text(path: Path, text: str, tries: int = 5) -> bool:
    """Append with retries; a locked log file must not kill a run (G9). Skips after 5 tries."""
    for i in range(tries):
        try:
            with open(path, "a", encoding="utf-8") as f:
                f.write(text)
            return True
        except OSError:
            time.sleep(0.2 * (2 ** i))
    return False


def _append(path: Path, row: dict) -> None:
    _append_text(path, json.dumps(row, default=float) + "\n")


def save_checkpoint(path: Path, t: int, m: Cortex, extra: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"t": t, "module": m.state_dict(), "harness": extra}, tmp)
    os.replace(tmp, path)


def latest_checkpoint(folder: Path) -> Path | None:
    files = sorted(Path(folder).glob("ck_*.pt"))
    return files[-1] if files else None


class Rolling:
    """The last few thousand rows of R and the events, for the online 5,000-step summary."""

    def __init__(self, n_modules: int, size: int = BLOCK + SHIFT + 200):
        self.rows = deque(maxlen=size)
        self.last_miss = np.full(n_modules, -np.inf)

    def add(self, t, R, hit, miss):
        self.last_miss = np.where(miss, t, self.last_miss)
        self.rows.append((t, R.copy(), hit.copy(), miss.copy(), self.last_miss.copy()))

    def summary(self, t: int) -> dict:
        steps = np.array([r[0] for r in self.rows])
        R = np.stack([r[1] for r in self.rows])
        hit = np.stack([r[2] for r in self.rows]).astype(bool)
        miss = np.stack([r[3] for r in self.rows]).astype(bool)
        last = np.stack([r[4] for r in self.rows])
        s = block_summary(R, hit, miss, steps, t - BLOCK - SHIFT + 1, t - SHIFT, last, t_max=t)
        s["t"] = t
        return s


def _set_aside(run_dir: Path, heavy: Path, t0: int, log) -> None:
    """Rows and trace chunks past t0 from a killed attempt go to an 'aside' folder."""
    aside = run_dir / f"aside_after_{t0}"
    for f in chunk_files(heavy / "trace"):
        lo, _ = chunk_range(f)
        if lo > t0:
            (heavy / f"trace_aside_after_{t0}").mkdir(exist_ok=True)
            shutil.move(str(f), str(heavy / f"trace_aside_after_{t0}" / f.name))
            log(f"set aside {f.name}")
    for name in ("counts.jsonl", "summaries.jsonl"):
        p = run_dir / name
        if not p.exists():
            continue
        keep, drop = [], []
        for line in p.read_text().splitlines():
            (keep if json.loads(line)["t"] <= t0 else drop).append(line)
        if drop:
            aside.mkdir(exist_ok=True)
            (aside / name).write_text("\n".join(drop) + "\n")
        p.write_text("\n".join(keep) + ("\n" if keep else ""))


def train(cfg: Config, run_dir: Path, heavy_dir: Path, resume: bool = False) -> None:
    run_dir, heavy = Path(run_dir), Path(heavy_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    heavy.mkdir(parents=True, exist_ok=True)
    console = run_dir / "console.log"

    def log(msg: str) -> None:
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        _append_text(console, line + "\n")

    setup_torch(cfg.threads)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))
    m = Cortex(cfg)
    I = cfg.modules
    rolling = Rolling(I)
    seed = env_seed(cfg.env_seed)
    t0 = 0
    if resume:
        ck_path = latest_checkpoint(heavy / "checkpoints")
        if ck_path is None:
            raise FileNotFoundError("no checkpoint to resume from")
        ck = torch.load(ck_path, map_location=m.device, weights_only=False)
        m.load_state_dict(ck["module"])
        t0 = int(ck["t"])
        _set_aside(run_dir, heavy, t0, log)
        # a fresh game with reseeded generators (H1, N10); the module is not reset
        env = Pong(I, seed + t0, screen=cfg.screen, pause_frames=cfg.pause_frames, show_junk=cfg.show_junk)
        env.reset()
        # rebuild the online summary's memory from the trace on disk
        if chunk_files(heavy / "trace"):
            tr = load_trace(heavy / "trace", t_max=t0)
            for i in range(max(0, len(tr["steps"]) - rolling.rows.maxlen), len(tr["steps"])):
                rolling.add(int(tr["steps"][i]), tr["R"][i], tr["hit"][i] > 0, tr["miss"][i] > 0)
            all_miss = tr["miss"] > 0
            for j in range(I):
                idx = np.flatnonzero(all_miss[:, j])
                rolling.last_miss[j] = tr["steps"][idx[-1]] if len(idx) else -np.inf
        log(f"resumed from {ck_path.name} at t={t0}: fresh game, serve seed + {t0}")
    else:
        if latest_checkpoint(heavy / "checkpoints") is not None:
            raise FileExistsError(f"{heavy} already has checkpoints; use --resume or a new run name")
        env = Pong(I, seed, screen=cfg.screen, pause_frames=cfg.pause_frames, show_junk=cfg.show_junk)
        m.reset(env.reset())
        log(f"start {cfg.name}: screen={cfg.screen} steps={cfg.steps} config hash {cfg.hash()} "
            f"device={torch.cuda.get_device_name(0) if m.device.type == 'cuda' else 'cpu'}")

    trace = Trace(heavy / "trace", I, cfg.trace_chunk)
    serves = ServeCounter(I)
    window = {"hit": np.zeros(I, int), "miss": np.zeros(I, int), "btn": np.zeros((I, 3), int), "waits": [[] for _ in range(I)],
              "fh": np.zeros((I, 2), int), "fn": np.zeros((I, 2), int), "R": np.zeros(I), "lam": np.zeros(I), "n": 0}
    was_paused = np.zeros(I, bool)
    stop_file = run_dir / "STOP"
    t_wall = time.time()
    t_last = t0
    t = t0
    for t in range(t0 + 1, cfg.steps + 1):
        a = m.act(t)
        x, info = env.step(a)
        logm = m.learn(t, x, a)
        trace.add(t, logm, info, m.last_ppo)
        rolling.add(t, logm["R"], info["hit"], info["miss"])
        # game counts (harness only)
        fh0, fn0 = serves.fresh_hits.copy(), serves.fresh_serves.copy()
        serves.update(info)
        window["fh"] += serves.fresh_hits - fh0
        window["fn"] += serves.fresh_serves - fn0
        window["hit"] += info["hit"]
        window["miss"] += info["miss"]
        np.add.at(window["btn"], (np.arange(I), a), 1)
        resumed = was_paused & ~info["paused"]
        for j in np.flatnonzero(resumed):
            window["waits"][j].append(float(info["yp"][j]))
        was_paused = info["paused"].copy()
        window["R"] += logm["R"]
        window["lam"] += logm["lam"]
        window["n"] += 1

        if trace.full:
            trace.flush()
        if t % BLOCK == 0 and len(rolling.rows) > 100:
            s = rolling.summary(t)
            _append(run_dir / "summaries.jsonl", s)
            av = ["  --  " if v is None else f"{v:+6.2f}" for v in s["aversion"]]
            log(f"t={t} junk aversion (miss - hit, SD of calm play, lags 0-19): {' '.join(av)}")
        if t % 1000 == 0:
            now = time.time()
            sps = (t - t_last) / (now - t_wall)
            t_wall, t_last = now, t
            arr = window["hit"] + window["miss"]
            row = {"t": t, "hits": window["hit"].tolist(), "misses": window["miss"].tolist(),
                   "fresh_hits": window["fh"].tolist(), "fresh_serves": window["fn"].tolist(),
                   "buttons": window["btn"].tolist(),
                   "waits": [[float(np.percentile(w, q)) for q in (25, 50, 75)] if w else None for w in window["waits"]],
                   "R_mean": (window["R"] / window["n"]).tolist(), "lam_mean": (window["lam"] / window["n"]).tolist(),
                   "steps_per_s": sps}
            _append(run_dir / "counts.jsonl", row)
            bounce = " ".join(f"{h / max(n, 1):.2f}" for h, n in zip(window["hit"], arr))
            pm = logm.get("m")
            msg = (f"t={t} {sps:.1f} st/s | bounce {bounce} | R {np.mean(logm['R']):+.2f} lam {np.mean(row['lam_mean']):.2f} "
                   f"strain {np.mean(logm['strain']):.2f} bore {np.mean(logm['bore']):.2f} T {np.mean(logm['temp']):.2f} "
                   f"err {np.mean(logm['err']):.3f} raw {np.mean(logm['raw']):.2e} inh {np.mean(logm['inh']):.3f}")
            if pm is not None:
                msg += f" | m1 {' '.join(f'{v:.2f}' for v in pm[:, 0])} ce1 {np.mean(logm['ce'][:, 0]):.3f}"
            log(msg)
            _write_retry(run_dir / "progress.json", json.dumps({"t": t, "steps": cfg.steps, "steps_per_s": sps,
                                                                "time": time.strftime("%Y-%m-%d %H:%M:%S")}))
            for k in ("hit", "miss", "btn", "fh", "fn", "R", "lam"):
                window[k][:] = 0
            window["waits"] = [[] for _ in range(I)]
            window["n"] = 0
        stop = t % 100 == 0 and stop_file.exists()
        if t % cfg.checkpoint_every == 0 or t == cfg.steps or stop:
            trace.flush()
            save_checkpoint(heavy / "checkpoints" / f"ck_{t:07d}.pt", t, m, {"serves": serves.state()})
            log(f"checkpoint at t={t}")
        if stop:
            log(f"stop file found: stopped cleanly at t={t}")
            stop_file.unlink()
            return
    log(f"finished at t={t}")
