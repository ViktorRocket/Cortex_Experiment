# Build notes: clean-room rebuild

What was built, where the spec left a choice and what was chosen, what was
measured, and what went wrong. Newest entries at the bottom of each section.
The spec is `SPEC_todo/cortex_clean_room_spec.md` (v1, 2026-12-15); the
project's aims are in `SPEC_todo/INTENTIONS.md`.

**Clean room:** this rebuild was written from the spec alone. The heavy-output
folder `D:\work_stuff\Cortex_Expperiment_2_heavy_stuff` holds the old source
(`src.zip`) and old outputs; they were not opened. New heavy outputs go to its
`clean_rework\` subfolder only.

---

## 2026-12-16: the rebuild

### Machine and software
Same as the reference machine (spec G1): Python 3.12.8, PyTorch 2.11.0+cu128,
CUDA 12.8, cuDNN 9.19 (91900), driver 572.61, GTX 1650 4 GB, Windows 11.

### Environment calibration (spec 6.4): passes
`scripts/calibrate_env.py` → `reports/calibration.json`. Seeds 995–997, 40,000 steps each.

| Pass criterion | Result | Tolerance |
|---|---|---|
| Fair die, 4 dice × 3 seeds pooled | 14.35% (n 7,064) | 13.7 ± 1.5 |
| Parked curve, worst height | 1.92 points off (height 71: 22.1 vs 20.2) | ± 2 |
| Mid-court tops 32–44 | 0.0% | exactly 0 |
| Tracker | 100% of all arrivals | 100% |

- Fresh serves per parked height match the sanity row: 2,000–2,300 per seed near the walls, 3,270–3,290 mid-court.
- Any parked paddle: 0% in one half (matches).
- **Diagnostic row that differs:** the best parked height is **65 px on every seed** (22.9–25.4%), where the reference had 11 px (22.6–23.9%). The game is mirror-symmetric, y_b → 82 − y_b, y_p → 76 − y_p, so 65 is the mirror image of 11. `tests/test_pong.py::test_mirror_symmetry` shows that a paddle parked at 11 and one at 65, fed mirrored serves, play identical games for 20,000 steps. Neither curve shows a systematic up/down difference (mean upper − lower: here −0.25 points, the reference +0.04). Reading: noise among near-equal heights, not a bug. The out-of-sample best parked paddle (6.2) picks 65, 65, 65 and scores 24.2% (n 5,904).

### Choices where the spec left room
None of these changes what the spec describes; they fill gaps. Bitwise matching with the old runs isn't required (spec 2).

1. **Generator names.** The spec gives "300:p_value_init", "300:p_value_replay", "<seed>:env" and "<seed + 1000>:act". The others are "300:init", "300:wiring", "300:bootstrap" (CPU) and "300:acting", "300:replay", "300:ppo" (GPU), seeded as the spec says (SHA-256, first 8 bytes, little-endian, top bit cleared).
2. **Environment generators** are numpy PCG64. The junk is drawn as random bytes unpacked into bits, so each pixel is 1 with probability 0.5, drawn fresh every step.
3. **Players that don't look at the screen** (die, parked, tracker) run with rendering off, so no junk is drawn. The junk generator is separate, so the serves are unchanged.
4. **The core runs on the CPU in numpy float64**, with its inputs (raw ERV, F's error, ACh, the 2,048 com values) copied over once per step. ERV is computed in float64 from F's float32 μ and log σ².
5. **The decoder's TEMP** is read from the core's state. It is the same number as the TEMP chemical, which is that value in float32.
6. **Contact height** is recorded by the environment directly (ball centre on the arrival step, before any re-serve), rather than rebuilt afterwards as the old harness did.
7. **"Where the module waits"** is the paddle top on the step the pause ends, i.e. where it stands when play resumes.
8. **Trace chunks are 10,000 steps** (the reference used 20,000), and the trace is also flushed at every checkpoint, so no chunk straddles a checkpoint and a resume can set aside exactly the rows past t₀.
9. **Gradients go into one flat buffer per role.** Autograd sees one leaf per weight matrix; each leaf shares storage with the role's flat parameter tensor, and its .grad is a view of one flat gradient buffer. Backward therefore accumulates in place, and the fused Adam, the per-cell clip and the shadow update all work on the flat tensors. The maths is unchanged. (The first version sliced one flat tensor inside autograd; that cost about 33 ms per step in slice backward.)
10. **Adam** is PyTorch's fused kernel over lists of per-unit views, as in G5. F cells and F gate vectors have one view and one counter each, and masked-out units are left off the list. P, V and A have one view per module. P's per-module rate m_s is applied by one call per module with a tensor learning rate. `tests/test_parts.py` checks it against `torch.optim.Adam` per unit.
11. **Junk aversion** is computed two ways: online from a rolling window (monitoring only) and offline from the trace files (what `scripts/judge.py` uses). On the bars smoke run they agree to every digit.
12. **R2 mark 2** is coded as "in at least 3 of 4 modules", the spec writer's reading (10b), which still awaits the user's confirmation. The judgement file also reports the "any module" reading.

### Tests
`tests/` has 25 tests, all passing, run on whole modules on the CPU. They cover:
- the environment: the pause, serve-stream independence, the hit rule over several steps, mirror symmetry, the screens, fresh serves;
- the string's swap;
- the wiring rules and pool fractions;
- batched Adam against torch Adam;
- ERV and the core's warm-ups;
- the step-cycle timing (who sees what, when);
- F ignoring x_{t+1};
- no gradient into P;
- per-cell gradient reach;
- the outlook term leaving every other weight and draw unchanged;
- the first PPO ratio of 1;
- a bit-exact checkpoint round trip;
- frozen mode changing no weight;
- no use of a global random generator.

### Speed and memory (4 modules, outlook on, alone on the card)
| | Rebuild | Reference |
|---|---|---|
| bars | 13.1–14.1 steps/s | 11.6 |
| pixels | 13.1–13.3 steps/s | 11.1–12.0 |
| per step: P / F / acting | 56 / 11.6 / 5.9 ms | 63 / 10 / < 5 ms |
| frozen test | about 110 steps/s | about 18 (sharing the card) |
| memory after warm-up / peak alloc / peak reserved | 1.22 / 1.56 / 1.85 GB | 0.95 / 1.32 / 1.49 GB |
| checkpoint | 0.94 GB | 0.94 GB |

- Memory is higher because the gradient buffers persist (about 250 MB).
- With about 1 GB of the card used by the desktop, two runs won't fit together, so R1 and R2 run one after the other. The spec says that costs almost nothing.

### Smoke runs against the early reference numbers (post hoc, not judged)
| | bars (8k steps) | pixels (5k steps) | reference |
|---|---|---|---|
| λ_eff, t < 5,500 | 0.70–0.73 | 0.72–0.73 | ≈ 0.72 |
| λ_eff after boredom | 0.58 (t 7–8k) | — | 0.53–0.62 |
| strain | 0.72–0.81 | 0.71–0.78 | 0.71–0.78 |
| inhibition I | 0.000 | 0.000 | 0 throughout |
| junk aversion, first 5k block (SD) | −8.6, −11.1, −7.6, −6.6 | −25.5, −14.4, −13.8, −12.6 | bars −8.1 to −11.2; pixels −14.0 to −18.7 |
| P1 critical period at 5–8k | closing (m 0.20–1.00) | 0.45–1.00 | bars: closes to 0.05–0.2 within 10–60k |

- The pixel junk is more aversive than the bars junk, as in the reference.
- One pixel module is beyond the reference range and one is just short of it. The genomes are not bitwise the reference's, so module k here is not module k there.
- The GPU run is repeatable in practice: R1's t = 1,000 console line equals the bars smoke run's.

### Flops and fixes during the build
- **Slice backward (performance).** The first version took 130 ms per step, a third of it in autograd's backward of slices of the flat parameter tensors, and used an unfused Adam. Fixed with choices 9 and 10 above; now 77 ms per step.
- **Resume bug.** `torch.load(map_location=cuda)` moved CPU-side state (outlook ring ids, rollout scalars) to the GPU, and loading failed. Fixed; resume and the stop file were then tested on the bars smoke run (stopped at 6,300, resumed to 8,000).
- **Aborted first launch.** The run queue was first named `scripts/queue.py`, which shadows Python's `queue` module for every script in `scripts/`; torch failed to import and nothing trained. The script was renamed `scripts/run_plan.py`, and its retry logic now refuses to "resume" without a checkpoint. The logs of that launch are in `runs/_aborted_launch_1/`.

### Runs launched
`scripts/run_plan.py` runs, in order:
1. R1 (bars, 500k);
2. the R1 judgement at 500k;
3. R2 (pixels, 600k);
4. the R2 judgement at 500k (judged);
5. the R2 judgement at 600k (reported).

The queue was launched detached on 2026-12-16 at 00:55.
- Light outputs are in `runs/`, and judgements in `reports/<run>_<step>_judgement.json`.
- Checkpoints (every 50k) and traces are in `D:\work_stuff\Cortex_Expperiment_2_heavy_stuff\clean_rework\runs\`.
- To stop the queue cleanly: create `runs/<run>/STOP`, which ends the current run with a checkpoint and stops the queue. `scripts/run_plan.py` resumes later.

### Runs finished (2026-12-17 01:14)
- R1 trained 00:55–11:04 and R2 11:42–23:57, with no stops, resumes or errors. The judgements took 37–39 min each.
- **R1 passes all 4 marks, and R2 passes both.** Numbers against the references are in `reports/pause_report.md`.
- What differs from the old runs:
  - R2 at 500k plays above the parked paddle (31.4% against 24.2%), with 3 modules using the ball;
  - R2 at 600k is back at parked level, with 2 modules at the top wall;
  - R1's module 4 covers the upper half at only 27%.
- **Section 1 item 3:** no attractive phase at any resolution, post hoc. The junk is aversive from the first miss in both runs.

### Packaged as v0.1 (2026-12-17)
- README, MIT license, CITATION.cff, and SHA-256 hashes of the three judged checkpoints (`reports/checkpoints.sha256`).
- **Harness only:** `scripts/train.py`, `judge.py` and `run_plan.py` now take the heavy-output root from the environment variable `CORTEX_HEAVY_ROOT`, defaulting to the same folder as before, so the repository runs on other machines. No result changes.

### Demo video (2026-12-17, after v0.1 was tagged)
- **The scripts:** `demo/record.py` and `demo/render.py`. The output is `docs/media/pong_cells_bars.mp4` (86 s, 1920 × 1080, 40 fps, 2× game speed) plus a 10 s GIF for the README.
- **First break in the clean room, at the user's request.** The look and layout were taken from the original work. These were the first original-work files opened in this rebuild:
  - the development animation, `demo/animate.py`, and its helper `demo/development.py`;
  - the Pong video, `videos/demo/pong_cells_dish.mp4`.
  - All three are visualisation.
  - `development.py` does call into the original module, so some of its class and attribute names were seen. No module source file was opened.
  - v0.1 was tagged before any of this, so its claim to be a rebuild from the spec alone stands.
- **Recording:**
  - the R1 checkpoint at 500k, loaded as in the frozen test, with learning off;
  - module 3, chosen by rule: its frozen score, 54.0%, is closest to the pooled 58.9%;
  - env seed 2026, which was used neither in training nor in the frozen test;
  - 8,000 steps: 59 hits, 31 misses, so 65.6% of arrivals.
- **The clip:** 2,400 steps from step 4,838, chosen by rule: it starts where play resumes and has the hit rate closest to the whole recording (65.5% against 65.6%).
- **The A cell shown:** cell 27, chosen by rule: its own vote matches the pressed button most often (70%).
- **Tools:** the user installed matplotlib in `.venv`. ffmpeg was the imageio-ffmpeg binary already on this machine, named through the `FFMPEG` environment variable.

### Noise figures (2026-12-17, post hoc)
- **Why:** the user asked for the noise's effect as still images, less jittery than the video, which follows one module through 31 misses.
- **The script:** `demo/noise_figures.py` writes `docs/media/noise_groups.png`, `noise_drive.png` and `noise_training.png`. Harness-side only: nothing in the module changed.
- **Frozen recording:**
  - the R1 checkpoint at 500k, loaded as in the frozen test, all 4 modules;
  - env seeds 2026–2028 (used neither in training nor in the frozen test), 8,000 steps each, the checkpoint restored afresh for each seed;
  - 705 hits and 295 misses. Module 2 misses rarely (6, 7 and 4 per stream), so it adds mostly hits.
  - The cache is `HEAVY_ROOT/demo/noise_frozen_R1_bars_500000.npz`. A second recording, made to store the events too, gave the same counts: the recording is deterministic.
- **Units:**
  - activity = mean |z| of a cell's 16 output lines, z against that line's calm mean and SD (≥ 60 steps after the last miss, as in 6.3), averaged over the group, minus the group's calm mean;
  - R, C and P in SD of calm play;
  - training R is z-scored within each 5,000-step block of 400–500k, as the measure does.
- **The later hump (dip, for R and P) after a miss is the next serve,** checked in the data, not assumed:
  - after a miss the ball reaches the paddle again after a median of 2.35 s;
  - that arrival is missed 39% of the time on bars and 72% on pixels (training, 400–500k), and 40% frozen;
  - after a hit the next arrival is about 5.7 s away, outside the window.
- **Seen, not explained:** on pixels R sags to about −2 SD around contact on hits as well. Bars don't show this. It narrows the measured aversion on pixels (−2.5 to −3.5 against −4.8 to −5.2 on bars).

### Open for the user (from spec 10b)
- R2 mark 2: confirm "3 of 4 modules".
- Section 1, item 3, "after a brief attractive phase": section 7 doesn't test it. The judgement reports the first 5k block's aversion, which was already strongly negative in the smoke runs, as in the references.
