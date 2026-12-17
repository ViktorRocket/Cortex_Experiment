# Cortex clean rework

**Read `SPEC_todo/INTENTIONS.md` first, every session.** If a change conflicts with it, stop and ask the user.

- The build contract is `SPEC_todo/cortex_clean_room_spec.md` (v1). Section 10a lists what looks like a bug but must stay.
- Build notes, decisions and flops are in `docs/NOTES.md`. Record every change inside the module there, with its reason.

## Rules that are easy to break
- **Clean room:** don't open the old source or outputs in `D:\work_stuff\Cortex_Expperiment_2_heavy_stuff` (e.g. `src.zip`). Write new heavy outputs only under its `clean_rework\` subfolder.
- **Electrode rule:** the module receives only the frame and its executed button. Hits, misses, scores and game state go to the harness for logging and judging, never back into the module.
- **Reproduce before improving:** reference defaults live in `src/cortex/config.py`. A changed default is a design change.
- **Pass marks** are fixed in `src/cortex/harness/judge.py` (spec section 7). Anything looked at after a run is post hoc.
- Never name a script after a stdlib module (`scripts/queue.py` broke torch's imports once).

## Layout
- `src/cortex/env/pong.py`: active Pong; bars or pixels; the junk pause.
- `src/cortex/module/`: the module.
  - `agent.py`: act/learn in the step order of 4.13.
  - `psheets.py`, `fgroups.py`, `va.py`, `core.py`, `homeostasis.py`: the parts.
  - `comstring.py`, `wiring.py`, `cells.py`, `adam.py`: shared machinery.
- `src/cortex/harness/`:
  - `train.py`: runner, trace, checkpoints, stop file, resume;
  - `frozen.py`: frozen test;
  - `calibrate.py`: environment calibration and the die and parked arms;
  - `aversion.py`: junk-aversion measure (6.3);
  - `judge.py`: section 7 marks.
- `scripts/`: `calibrate_env.py`, `train.py`, `judge.py`, `run_plan.py` (the R1 → R2 queue).
- `configs/`: run plans (`r1_bars.yaml`, `r2_pixels.yaml`).
- `demo/`: `record.py` (a frozen module playing, saved per step) and `render.py` (the video in `docs/media/`; numpy and matplotlib only).

## Commands
- Python: `.venv/Scripts/python.exe` (3.12.8, torch 2.11.0+cu128).
- Tests: `.venv/Scripts/python.exe -m pytest` (CPU, about 1 min).
- Calibrate: `.venv/Scripts/python.exe scripts/calibrate_env.py`.
- Train: `.venv/Scripts/python.exe scripts/train.py --plan configs/r1_bars.yaml [--resume] [--set key=value ...]`.
- Stop a run cleanly: create `runs/<name>/STOP`.
- Judge: `.venv/Scripts/python.exe scripts/judge.py --run R1_bars --mark R1 --ckpt-step 500000`.
- The GPU holds one training run at a time next to the desktop: run them one after the other.
- Demo: `.venv/Scripts/python.exe demo/record.py`, then `demo/render.py`.
  - The render needs ffmpeg. On this machine it is the imageio-ffmpeg binary in `C:\Users\Admin\_Python\Cortical_experiment_rework\.venv`, passed through the `FFMPEG` environment variable.
