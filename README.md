# Cortex module, v0.1: DishBrain's learning, rebuilt from base principles

By Viktor Rzhaksynskyi ([@ViktorRocket](https://github.com/ViktorRocket)).

**A self-organising, mostly predictive module that learns to play Pong from nothing but its own prediction errors. There is no score, no reward and no labels.** It was rebuilt in a clean room from a written specification, and it reproduced the original system's results.

- **Version 0.1** (2026-12-17) shows the base functionality.
- **On DishBrain-style bars** (a precooked input), 4 independent modules learn to return the ball far more often than a fair die or any parked paddle.
- **On raw pixels** they learn to use the ball.
- **On both screens**, the screen of random pixels shown after a miss becomes aversive to the module, as measured by its own internal drive.

---

## Why this exists

### A model you can run, instead of a theory you can only argue with

In 2022 Cortical Labs' **DishBrain** experiment showed that cultured neurons on an electrode array learn to play Pong ([Kagan et al., *Neuron* 2022](https://doi.org/10.1016/j.neuron.2022.09.001)).
- **The setup:** the cells received the ball's position through the electrodes. After a miss they got unpredictable stimulation.
- **The result:** they got better at hitting the ball. Nothing told them the score.
- **The usual explanation is a theory:** neurons act so as to make their input predictable.

Many theories of brain function are presented as frameworks that explain everything afterwards and commit to nothing you could run. This project takes the opposite route. A claim about how a piece of cortex learns counts when it meets four conditions:
1. it is a mechanism you can run;
2. it is built from local parts with simple rules;
3. it is written down precisely enough that someone else can rebuild it from the text alone;
4. that rebuild gets the same result.

The question is **how a cortical module works**: not a whole brain, and not one neuron.
- **Which actors** does it need?
- **What does each one** see, predict and learn from?
- **In what structure** do they live together, so that a world they can only see and act in starts to make sense to them?

Pong is the first test world. It is not the point. The expectation is that a module like this, given the visual input of any game, figures something out.

### Training on inference

The long-range goal is a system that **keeps learning while it runs**.
- **Today's AI** is trained once, frozen, shipped, and improved when a team of engineers pushes an update. However capable, that is a *virtual intelligence* in Mass Effect's terms. A release cycle is not self-improvement.
- **Proper AI needs** to learn from what it is doing, while it is doing it, from signals it makes itself.

This module has no training mode:
- **Every step** it acts on the frame in front of it, then learns from what happened, using only its own signals.
- **The frozen mode in the harness** exists only so that results can be judged.

### Side idea: migration through plasticity, not scanning

Suppose an artificial module learns by the same kind of local rules as the tissue around it, from the same kind of signals. A living brain could then recruit it the way it recruits new tissue: gradually, through ordinary neural plasticity.
- **That would make it a route into a computational substrate** that needs no invasive scan-and-copy.
- **This repository does not test that.** It is one reason the module is built from local parts that learn only from what they receive, and never from labels or a score.

---

## What v0.1 shows

Two runs. The pass marks were fixed in the spec *before* either run (spec section 7).
- **Frozen test:** learning off, on unseen serve seeds 995–997, 40,000 steps per arm per seed.
- **What is counted:** fresh serves only, meaning the first ball after each new serve, with an exact contact rule.
- **Old reference:** the original system's run with the same configuration.

### R1: bars + junk (precooked input), 500k steps. Passes all 4 marks

| Mark | Needed | v0.1 rebuild | Old reference |
|---|---|---|---|
| Fresh serves returned, 4 modules pooled | ≥ 47.3% and above the best parked paddle (z > 3) | **58.9%** (n 1,676), z 26.9 against the parked paddle's 24.2% | 57.3% (n 2,702) |
| Uses the ball (shown − hidden, z > 3) | 3 of 4 modules | **4 of 4** (z 15–20) | shown 48–66%, hidden 17–21% |
| At least 35% in each half of the court | 3 of 4 modules | **3 of 4** | 4 of 4 |
| Junk aversion below −1 SD (400–500k) | 3 of 4 modules | **4 of 4** (−4.8 to −5.2) | −4.5 to −5.3 |

- **Baselines:**
  - a fair die returns 14.4%;
  - the best parked paddle, chosen out of sample, returns 24.2%;
  - a parked paddle in mid-court returns 0%.
- **Training curve:** 25% in the first 100k steps and 61% in 400–500k, crossing 50% at about 211k. The reference went from 26% to 62.5%, crossing 50% at about 220k.

### R2: raw pixels + junk, 600k steps, judged at 500k. Passes both marks

| Mark | Needed | v0.1 rebuild | Old reference |
|---|---|---|---|
| Uses the ball (shown − hidden, z > 3) | 2 of 4 modules | **3 of 4** (z 8–10) | 2 of 4 |
| Junk aversion below −1 SD (400–500k) | 3 of 4 modules | **4 of 4** (−2.5 to −3.5) | −2.9 to −3.3 |
| *Reported, not judged:* pooled play | — | 31.4% at 500k (parked paddle 24.2%); 23.4% at 600k | 22.7% (parked paddle 23.3%) |

- **On pixels the modules react to the ball but play close to the parked-paddle level.** At 500k the rebuild was above it. By 600k two modules had settled into camping at the top wall, which the old long pixel runs also did.
- **Why pixels are harder:** the largest visual receptive field is 36 of 84 px, so no single sensory cell can compute "ball minus paddle". The bars hand the module that relation, which is why they are labelled precooked. A precooked result is a stepping stone, never a raw-input result.

### What "reproduced from the spec" means here

The rebuild was written from [the spec](SPEC_todo/cortex_clean_room_spec.md) alone. The original source was not opened.
- **The draws were new.** Its random draws, including each module's wiring, are not the old run's, so the rebuild is an independent run of the same design.
- **Bars:** it landed on the old numbers.
- **Pixels:** it reproduced what the marks test, use of the ball and aversion to the junk, but not the old run's level of play. The pixel result varies a lot from run to run.

Limits:
- **One run per setting.** Each run holds 4 modules with independent wiring.
- **Same machine and software as the old runs.**
- **Rebuildable is not the same as necessary.** The spec is detailed, and it keeps several details that look like bugs. Which mechanisms the result actually needs is the plug-out work still to do.

The full comparison is in [reports/pause_report.md](reports/pause_report.md).

---

## How it works: the actors, and where they live

### The structure

A module is **342 small neural cells in fixed roles, plus a weightless core**.
- **One shared place:** they never call each other. They live on one flat vector of numbers, the **com string**: 22,891 slots, double-buffered.
- **Writing:** every actor writes only its own slots.
- **Reading:** every actor reads only the slots its wiring gives it.
- **Gradients:** no gradient ever crosses from one part to another.
- **The genome:** the wiring is drawn once, when the module is built, and never changes during a run.

```mermaid
flowchart LR
    W["World: Pong, 84×84<br/>junk screen after a miss"]
    H["Harness<br/>hits, misses, scores:<br/>logging and judging only"]
    subgraph M["Module: 342 cells on one com string"]
        S[("com string<br/>22,891 slots<br/>double-buffered")]
        P["P sheets, 214 cells<br/>vision, three layers"]
        F["F groups, 16 × 5 cells<br/>predict the next drivers"]
        C{{"Core: no weights<br/>drive R + 7 other chemicals"}}
        V["V cells, 16<br/>critics"]
        A["A cells, 32<br/>actors"]
        D["Decoder<br/>vote → button"]
    end
    W -- "frame" --> S
    S --> P -- "3,424 drivers" --> S
    P -. "drivers, direct" .-> F
    F --> S
    F -. "μ, σ², error" .-> C
    C -- "chemicals" --> S
    S --> V --> S
    S --> A --> S
    S --> D -- "button" --> W
    D -- "executed button (efference)" --> S
    W -. "game state" .-> H
```

| Actor | Cells | What it does | What it learns from |
|---|---|---|---|
| **P sheets** (P1, P2, P3) | 169 + 36 + 9 | Turn the frame into 3,424 "driver" numbers. Receptive fields are 12, 24 and 36 px. | An inverse model ("which button caused this change?"), VICReg (keep outputs varied and decorrelated), and an *outlook* term (predict the coming return from two frames) |
| **F groups** | 16 groups × 5 | Recurrent cells. Each group predicts the next values of its 64 drivers, given the pressed button, with its own uncertainty. | Its own Gaussian prediction loss |
| **Core** | none (fixed rules) | Turns F's predictions into the drive **R** and other "chemicals" (dopamine-like, acetylcholine-like and others), and puts them back on the string | Nothing; it has no weights |
| **V cells** | 16 | Recurrent critics: predict the module's own coming R | PPO value loss on R |
| **A cells** | 32 | Recurrent actors: vote on the button | PPO policy loss on R, through the vote |
| **Homeostasis** | all F, V and A cells | Keeps each cell's output in a working range | Running statistics of its own outputs |

### The drive

**R mixes curiosity and predictability. Both are made inside the module.**
- **Curiosity** is how much the 5 members of an F group disagree, relative to their own uncertainty, minus boredom.
- **Predictability** is how low F's error is against its long-run average.
- **V and A learn by PPO on R.** That is a learning rule inside the module, not "plugging in RL": nothing in R comes from the game.

**What happens to the junk:**
- From the first miss on, F's error on the junk is high, so predictability drops and R falls below where it was before the miss.
- Within a few thousand steps F also learns to *expect* large error on the junk. Its members then stop disagreeing about it, so curiosity stops paying for it as well.
- R during the junk ends far below R after a hit: about −5 SD on bars and −3 SD on pixels.

The module never learns from the game's outcome. It learns only that its own drive is low during the junk.

### The electrode rule

DishBrain's experimenters controlled the electrodes, not the neurons. The same holds here.

**The game side chooses, and writes down:**
- what the screen shows: pixels, or the bars encoding;
- what follows a miss: 20 frames of random pixels, and a pause;
- the serve stream and the seeds.

**The module receives only:**
- the frame;
- the button it actually pressed.

Hits, misses, scores and game state go to the harness, for logging and judging, and never back into the module.

### One step

Every step runs `act(t)` and then `learn(t)`. There is no other mode in training.

1. **Act.**
   - The P sheets read the frame and put their drivers on the string.
   - V and A tick on what they read.
   - The decoder averages the 32 actors' votes and samples a button at the core's temperature.
2. **The world steps** with that button.
3. **Learn.**
   - P learns from the transition it just saw and the button that caused it.
   - F learns to predict the new drivers.
   - The core turns F's predictions into R and the other chemicals.
   - V and A store R; every 128 steps they run a PPO update on their own rollout.
   - Homeostasis adjusts each cell's output gain.

The exact order, including who sees what and when, is section 4.13 of the spec.

---

## Running it

Tested on Windows 11 with Python 3.12.8, PyTorch 2.11.0 + CUDA 12.8 and an NVIDIA GTX 1650 (4 GB). One training run needs about 1.6 GB of GPU memory at peak.

```powershell
git clone https://github.com/ViktorRocket/Cortex_Experiment.git
cd Cortex_Experiment
py -3.12 -m venv .venv
.venv/Scripts/python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv/Scripts/python.exe -m pip install -e . pytest

.venv/Scripts/python.exe -m pytest                      # 25 tests, CPU, about 1 min
.venv/Scripts/python.exe scripts/calibrate_env.py       # environment against the spec's baselines
```

Checkpoints and traces are large: about 25 GB for R1 and R2 together. Point them somewhere with room:

```powershell
$env:CORTEX_HEAVY_ROOT = "E:\cortex_heavy"
.venv/Scripts/python.exe scripts/train.py --plan configs/r1_bars.yaml            # R1, about 10 h on a GTX 1650
.venv/Scripts/python.exe scripts/judge.py --run R1_bars --mark R1 --ckpt-step 500000
.venv/Scripts/python.exe scripts/run_plan.py                                     # or the whole queue: R1 → judge → R2 → judge
```

- **Speed:** about 13.5 steps/s. R1 trains in about 10 h and R2 in about 12 h. Each judgement takes about 40 min.
- **Stopping cleanly:** create `runs/<name>/STOP`. The run then saves a checkpoint, and `--resume` continues from it.
- **Overrides:** use `--set key=value`, for example `--set screen=pixels steps=6000 name=smoke`.
  - Reference defaults are in [src/cortex/config.py](src/cortex/config.py). Changing one is a design change.
  - The plug-out switches (`outlook`, `f_gain`, `homeostasis`, `pause_frames`, `show_junk`) are there for the next experiments.
- **Light outputs** go to `runs/<name>/`, and judgements to `reports/`.

## Repository layout

| Path | What it holds |
|---|---|
| `src/cortex/env/pong.py` | Active Pong: bars or pixels, and the junk pause |
| `src/cortex/module/` | The module |
| `src/cortex/module/agent.py` | Act and learn, in the spec's step order |
| `src/cortex/module/psheets.py`, `fgroups.py`, `va.py`, `core.py`, `homeostasis.py` | The parts |
| `src/cortex/module/comstring.py`, `wiring.py`, `cells.py`, `adam.py` | Shared machinery: the string, the genome, batched cells and batched Adam |
| `src/cortex/harness/` | Training runner, frozen test, calibration, junk-aversion measure, the fixed pass marks |
| `scripts/` | Command-line entry points |
| `configs/` | The two run plans |
| `tests/` | Environment rules, step-cycle timing, gradient boundaries, checkpoint round trip |
| `SPEC_todo/` | The specification and the project's intentions |
| `docs/NOTES.md` | Build notes: every choice where the spec left room, what was measured, what went wrong |
| `docs/REFERENCES.md` | References, still being compiled |
| `reports/` | Calibration, judgements, the pause report, checkpoint hashes |
| `runs/` | Light logs of the v0.1 runs: console, counts per 1,000 steps, aversion summaries, the queue log, and one aborted launch kept as a record |

## The record

- **[SPEC_todo/INTENTIONS.md](SPEC_todo/INTENTIONS.md):** what the project is trying to do, and what it is not.
- **[SPEC_todo/cortex_clean_room_spec.md](SPEC_todo/cortex_clean_room_spec.md):** the build contract (v1, 2026-12-15).
  - Every constant is there, with its source.
  - So are 59 non-obvious details. Several of them look like bugs and must stay.
  - The pass marks were fixed before the runs.
- **[docs/NOTES.md](docs/NOTES.md):** how the rebuild went, including its flops.
- **[docs/REFERENCES.md](docs/REFERENCES.md):** DishBrain, and where each technique the module uses comes from.
  - The list is still incomplete.
  - Its to-do section covers the wider reading the theory draws on.
- **[reports/pause_report.md](reports/pause_report.md):** v0.1 against the references, and what came out differently.
- **[reports/checkpoints.sha256](reports/checkpoints.sha256):** SHA-256 hashes of the three judged checkpoints (0.94 GB each, not in the repository).
  - The hashes tie the exact trained modules to this version's timestamp.
  - The checkpoints and the full per-step traces are available on request.
- **The clean room:** the spec was written from the original working code. The rebuild session saw only the spec and the intentions. The original code is not part of this repository.

## What is not shown yet

- **That the junk is what does the teaching.** That needs the silent control: the same pause, with no junk on screen.
- **Which mechanisms are needed.** Each one has to be plugged out to see what breaks: the outlook term, F's gain control, homeostasis, the pause.
- **Whether the pixel result is typical.** The old and new pixel runs disagree on the level of play, so a second pixel run with a new seed is needed.
- **Roles that grow by development** instead of being laid out by hand.
- **Raw input from other games.**

## AI use notice

This project was built with heavy use of AI.
- **Who wrote what:** most of the code, the specification and the experiment notes were written by Claude (Anthropic), under the author's direction.
  - Over the project's life, the Claude models used were mostly Opus and Sonnet, from version 4.5 to 5.5, as new versions became available and the experimental notes piled up.
  - This v0.1 clean-room rebuild was written by Claude Opus 5.5 from the spec.
- **The author's part:** the research question, the theory being tested, the experiment design, the decisions, and the judgement of what the results mean.

## Citing

See [CITATION.cff](CITATION.cff). Please cite the version you used. This is v0.1.

## License

[MIT](LICENSE), © 2026 Viktor Rzhaksynskyi. Use it for whatever you like, and keep the copyright notice.
