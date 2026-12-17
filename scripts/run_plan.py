"""Run the plan in order on the one GPU: R1 -> judge R1 -> R2 -> judge R2 (500k, judged) -> R2 at 600k (reported).

A training step that crashes is resumed from its last checkpoint, at most 3
times; every resume is logged (a resumed run is not "in one piece", spec 6.1).
Create runs/QUEUE_STOP to stop the queue between steps; to stop a training run
cleanly mid-way, create runs/<run>/STOP (the queue then stops too).

Usage: python scripts/run_plan.py   (launch it detached; it logs to runs/queue.log)
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

PY = sys.executable
HEAVY = Path(os.environ.get("CORTEX_HEAVY_ROOT", r"D:\work_stuff\Cortex_Expperiment_2_heavy_stuff\clean_rework")) / "runs"
LOG = Path("runs/queue.log")
STOP = Path("runs/QUEUE_STOP")


def log(msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(args: list, out: Path) -> int:
    log("run: " + " ".join(args))
    with open(out, "a", encoding="utf-8") as f:
        return subprocess.run([PY] + args, stdout=f, stderr=subprocess.STDOUT).returncode


def train(plan: str, name: str, steps: int) -> bool:
    ck_dir = HEAVY / name / "checkpoints"
    final = ck_dir / f"ck_{steps:07d}.pt"
    resumes = 0
    while True:
        has_ck = ck_dir.exists() and any(ck_dir.glob("ck_*.pt"))
        args = ["scripts/train.py", "--plan", plan] + (["--resume"] if has_ck else [])
        code = run(args, Path(f"runs/{name}_stdout.log"))
        if final.exists():
            log(f"{name}: finished ({final.name})")
            return True
        if code == 0:
            log(f"{name}: stopped before the end (stop file); queue stops")
            return False
        if not (ck_dir.exists() and any(ck_dir.glob("ck_*.pt"))):
            log(f"{name}: exit code {code} with no checkpoint to resume from; queue stops")
            return False
        if resumes == 3:
            log(f"{name}: exit code {code}; gave up after 3 resumes")
            return False
        resumes += 1
        log(f"{name}: exit code {code}; resume {resumes}/3 from the last checkpoint")
        time.sleep(30)


def main():
    Path("runs").mkdir(exist_ok=True)
    steps = [
        ("train", ("configs/r1_bars.yaml", "R1_bars", 500_000)),
        ("judge", ["scripts/judge.py", "--run", "R1_bars", "--mark", "R1", "--ckpt-step", "500000"]),
        ("train", ("configs/r2_pixels.yaml", "R2_pixels", 600_000)),
        ("judge", ["scripts/judge.py", "--run", "R2_pixels", "--mark", "R2", "--ckpt-step", "500000"]),
        ("judge", ["scripts/judge.py", "--run", "R2_pixels", "--mark", "R2", "--ckpt-step", "600000",
                   "--aversion-from", "505000", "--aversion-to", "600000"]),
    ]
    for kind, spec in steps:
        if STOP.exists():
            log("QUEUE_STOP found; stopping")
            return
        if kind == "train":
            if not train(*spec):
                return
        else:
            code = run(spec, Path("runs/judge_stdout.log"))
            log(f"judge exit code {code}")
    log("queue finished")


if __name__ == "__main__":
    main()
