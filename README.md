# Cortex module, v0.1: DishBrain's learning, rebuilt from base principles

By Viktor Rzhaksynskyi ([@ViktorRocket](https://github.com/ViktorRocket)).

<p align="center">
  <a href="docs/media/pong_cells_bars.mp4"><img src="docs/media/pong_cells_bars.gif" width="100%" alt="One frozen module playing Pong on DishBrain-style bars. Panels: the game, the button vote, the shared com string, every cell's activity scrolling over the last 20 seconds, one actor cell's 100 units, ball and paddle height, and the module's internal drive R. A miss turns its screen to noise; every group's activity jumps and the drive drops."></a>
</p>
<p align="center"><sub>One module of run R1, frozen after 500k steps, on a serve stream it has never seen. This is a 10 s excerpt. The <a href="docs/media/pong_cells_bars.mp4">full 86 s video</a> also explains what you're seeing, gives the module's frozen-test score, and says how the clip was chosen (by a rule, not by eye). The same moments averaged over many events, without the jitter, are in <a href="#what-the-noise-does-averaged-over-many-events">What the noise does</a>.</sub></p>

**A self-organising, mostly predictive module that learns to play Pong from nothing but its own prediction errors. There is no score, no reward and no labels.** It was rebuilt in a clean room from a written specification, and it reproduced the original system's results.

- **Version 0.1** (2026-12-17) shows the base functionality.
- **On DishBrain-style bars[\*](#the-two-screens-pixels-and-bars)** (a precooked input), 4 independent modules learn to return the ball far more often than a fair die or any parked paddle[\*](#measuring-play-fresh-serves-and-the-frozen-test).
- **On raw pixels[\*](#the-two-screens-pixels-and-bars)** they learn to use the ball.
- **On both screens**, the junk[\*](#after-a-miss-the-junk) (pure noise, shown after a miss) becomes aversive to the module, as measured by its own internal drive[\*](#junk-aversion).

**About the asterisks.** A term followed by an asterisk, like junk[\*](#after-a-miss-the-junk), is shorthand. Each one stands for an exact procedure, and the asterisk links to it in [The world, spelled out](#the-world-spelled-out).
- "Junk" or "bars" sounds like a small detail. Each is a rule that had to be pinned to the step, tested and calibrated before any module ran.
- The short word hides that work. It doesn't mean the work wasn't done.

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

## The world, spelled out

Everything below is fixed in section 3 of [the spec](SPEC_todo/cortex_clean_room_spec.md), down to the order of operations within one step. Off-by-one differences there change the results.

### The game

- **One step is one frame:** an 84 × 84 greyscale image, with values from 0 to 1.
- **The paddle:** 2 px wide and 8 px tall, on the left edge.
  - The module has three buttons: up (3 px), down (3 px) and stay.
  - A button moves the paddle on the same step.
- **The ball:** 2 × 2 px, always moving at 2 px per step.
  - It bounces off the top, bottom and right walls.
  - A serve takes about 20–40 steps to reach the paddle.
- **The serve:** from the centre of the court, towards the paddle, at a random angle of 20–60° up or down.
- **A hit** happens when the ball's rows overlap the paddle's rows while the ball is in the paddle's column. That is checked on each of the 1–3 steps it spends there, and the paddle may move in between.
- **The return angle (active Pong):** where the ball meets the paddle sets the angle it leaves at.
  - The centre of the paddle sends it out at a shallow 20°.
  - An edge sends it out at a steep 60°.
  - Nothing goes out shallower than 20°.

### The two screens: pixels and bars

- **Pixels (raw):** the paddle and the ball in white on black. That is 20 lit pixels out of 7,056; everything else is 0.
- **Bars (precooked: the DishBrain-style input):**
  - The screen is cut into 8 horizontal bands of 10 rows each, and exactly one band is lit.
  - **Which band** says where the ball is relative to the paddle's centre.
    - The boundaries are at 0, ±5, ±12.5 and ±25 px, so the bands are finest near the paddle.
    - The two middle bands mean "the paddle would meet the ball now".
  - **How bright** the band is says how near the ball is: 0.1 at the far wall, 1.0 at the paddle.
  - The paddle itself isn't drawn.
  - This hands the module the one relation it needs, "the ball is above or below me, and coming soon". That is why bars are labelled precooked. DishBrain's electrodes did the same job for the neurons.
- **Hidden (test only):** for the "hidden" arm of the frozen test, the ball is removed from the pixel screen and the bars screen goes all black.
  - Everything else stays exactly the same: physics, hits, misses and junk.
  - The module never sees a hidden screen in training.

### After a miss: the junk

"Junk" is the noise insertion. It is the whole of the feedback the game gives.
- **What it is:** each of the 7,056 pixels is set to 0 or 1 by a fair coin flip, drawn fresh on every frame.
  - That is maximal-entropy noise. There is nothing in it to predict, and nothing to learn except that it is unpredictable.
- **How long:** 20 frames. During those 20 steps the game is frozen.
  - The buttons don't move the paddle.
  - The module's record of which button it pressed still updates.
- **What comes after:** the ball has already been re-served. When the noise ends, the court reappears with the new serve at the centre and the paddle where it was at the miss.
- **What a hit gets:** nothing. Play simply continues.
  - DishBrain also gave a short predictable stimulus after a hit; this setup doesn't.
  - The junk is the only event in the game the module could find unpleasant.
  - Nothing tells the module that a miss is bad. Whether the junk becomes unpleasant is left entirely to the module's own prediction machinery.
- **The coin flips** come from their own random generator, which draws on every step whether the junk is shown or not.
  - So the serves are identical with or without the junk.
  - That is what makes a "silent" control possible later: the same pause and the same serves, without the noise.

### What the module receives

Each step the module receives the frame and the button it actually pressed, as 3 numbers. Nothing else.
- **Not:** the score, whether it hit or missed, or the ball's position as a number.
- **The harness:** it records all of those, for judging only, and never feeds any of them back.

### Measuring play: fresh serves and the frozen test

- **Arrival:** the ball reaching the paddle's column, whether it is a hit or a miss.
- **Fresh serve:** the first arrival after a miss.
  - Only fresh serves are counted.
  - Their path is set by the random serve, not by how the module hit the ball before, so a module can't inflate its score by setting up easy returns for itself.
- **Frozen test:** the checkpoint is loaded and all learning is switched off.
  - It plays on 3 serve sequences never used in training, for 40,000 steps each.
  - It plays in four arms:
    - **shown:** the normal screen;
    - **hidden:** the ball or bars blanked out, which tests whether the module uses what it sees;
    - **die:** a fair die pressing random buttons;
    - **parked:** 108 parked paddles, 27 fixed heights × 4. Each one holds its height and never reacts.
- **Best parked paddle:** for each sequence, the height is chosen on the other two and scored on this one.
  - A parked paddle still returns some serves: the best height gets 24%.
  - The serve geometry never brings a fresh serve to mid-court height, so a paddle parked in the middle returns none at all.
- **The comparisons:** "Above the parked paddle" and "shown minus hidden" both use a two-proportion z-test.

### Junk aversion

This is measured on the module's own drive R, which the harness logs during training and never feeds back.
- **The comparison:** average R over the 20 steps from a miss (the junk) is compared with average R over the 20 steps from a hit.
- **The units:** standard deviations of R during calm play, at least 60 steps after the last miss.
- **When:** it is computed in blocks of 5,000 steps. The pass mark uses 400–500k.
- **What it means:** below −1 SD means that, by the module's own measure, the junk is clearly worse than a hit.

### What the shorthand hides

- **The environment is calibrated before any module plays.**
  - A fair die must return 13.7 ± 1.5% of fresh serves.
  - Each parked height must land within 2 points of the reference curve.
  - Mid-court parked paddles must return exactly 0%.
  - A paddle that follows the ball must return 100%.
  - The results are in [reports/calibration.json](reports/calibration.json).
- **A loophole was closed.** An earlier version of the game let a paddle parked in a corner keep endless rallies going: 67% bounced, with rallies of 170+. A predictability-seeking module farmed that. Active Pong closed it: the return angle depends on where the ball hits, never goes shallower than 20°, and the paddle is 8 px tall.
- **Tests pin the rules:**
  - the pause;
  - the serves being independent of the junk;
  - the hit rule across several steps;
  - the court's mirror symmetry;
  - the screens;
  - the fresh-serve count.

---

## What v0.1 shows

Two runs. The pass marks were fixed in the spec *before* either run (spec section 7).
- **Frozen test[\*](#measuring-play-fresh-serves-and-the-frozen-test):** learning off, on unseen serve seeds 995–997, 40,000 steps per arm per seed.
- **What is counted:** fresh serves[\*](#measuring-play-fresh-serves-and-the-frozen-test) only, meaning the first ball after each new serve, with an exact contact rule.
- **Old reference:** the original system's run with the same configuration.

### R1: bars + junk (precooked input), 500k steps. Passes all 4 marks

| Mark | Needed | v0.1 rebuild | Old reference |
|---|---|---|---|
| Fresh serves returned, 4 modules pooled | ≥ 47.3% and above the best parked paddle (z > 3) | **58.9%** (n 1,676), z 26.9 against the parked paddle's 24.2% | 57.3% (n 2,702) |
| Uses the ball (shown − hidden[\*](#the-two-screens-pixels-and-bars), z > 3) | 3 of 4 modules | **4 of 4** (z 15–20) | shown 48–66%, hidden 17–21% |
| At least 35% in each half of the court | 3 of 4 modules | **3 of 4** | 4 of 4 |
| Junk aversion[\*](#junk-aversion) below −1 SD (400–500k) | 3 of 4 modules | **4 of 4** (−4.8 to −5.2) | −4.5 to −5.3 |

- **Baselines[\*](#measuring-play-fresh-serves-and-the-frozen-test):**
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

### What the noise does, averaged over many events

The video follows one module for 400 seconds, so its curves are jittery. The three figures below average the same moments over hundreds to thousands of hits and misses, with 95% confidence bands. They are descriptive and post hoc: they were made after the runs were judged, and the marks are the tables above. The script is `demo/noise_figures.py`.

**How to read them:**
- **Time 0** is the ball reaching the paddle. After a miss, the screen is noise for the next second (shaded red). After a hit, the game simply goes on.
- **Units:** distance from calm play, in standard deviations (SD). Calm play means 60 or more steps after the last miss, as in the junk-aversion measure[\*](#junk-aversion). 0 is an ordinary moment of play.
- **A group's activity** is how far its cells' output lines are from their calm levels, averaged over the group.

<p align="center"><img src="docs/media/noise_groups.png" width="100%" alt="Six panels, one per group (P1, P2, P3, F, V, A): activity around a hit and around a miss. During the second of noise after a miss every group's activity jumps, most in P1 (about 6 SD), and it returns when the court comes back. A hit gives a small peak at contact."></p>

**Every group, frozen.** All 4 R1 modules at 500k, learning off, on 3 serve streams none of them had seen: 705 hits and 295 misses.
- **The noise reaches every group.** The most is in P1, the sheet that looks at the screen (about 6 SD). It is less further in: P2, P3 and V about 1.2–1.8 SD, F about 0.75 SD, A about 0.6 SD.
- **The sensory sheets switch on and off with the noise. The deeper cells lag.** A, the cells that press the buttons, climbs through the whole second instead of jumping. V and A take about half a second to settle once the court is back.
- **A hit has its own, smaller signature.** The deeper sensory sheets, P2 and P3, peak at contact and settle within half a second.
- **The later hump after a miss is the next serve.** The ball is re-served at once and arrives about 2.3 s later, and 40% of those arrivals are missed too.

<p align="center"><img src="docs/media/noise_drive.png" width="100%" alt="Three panels: the drive R, curiosity C and predictability P around a hit and a miss. During the noise P falls to about minus 20 SD and R to about minus 4 to minus 5 SD; curiosity jumps at the start of the noise and fades; R and C spike when the court returns."></p>

**The drive, frozen.** The same events. R is the module's internal drive[\*](#the-drive), the mix of curiosity C and predictability P.
- **Predictability collapses for the whole second:** about −20 SD. F cannot predict noise.
- **R drops** to about −6.7 SD on the first noise frame and stays at about −4 to −5 SD until the noise ends.
- **Curiosity jumps when the noise starts** (about +1.7 SD) and fades to near calm within the second. The modules are frozen, so this fade is their state settling, not learning.
- **When the court returns, curiosity and R spike** for a step or two (about +4.7 and +4 SD): F's members briefly disagree about the returning court.

<p align="center"><img src="docs/media/noise_training.png" width="100%" alt="Two panels, bars and pixels: R in training over 400k to 500k steps around a hit and a miss, per module and pooled. After a miss R sits about 3 to 5 SD below calm for the judged second on bars and about 4 SD below on pixels; after a hit it stays near calm on bars and sags to about minus 2 SD on pixels."></p>

**Junk aversion in training, as the marks see it.** R over 400–500k steps, the window that marks R1.4 and R2.2 judge: 2,765 hits and 1,614 misses on bars, 1,516 hits and 4,688 misses on pixels. Thin lines are single modules, and the 4 lie close together.
- **The same shape as frozen:** a drop on the first noise frame, a floor through the second, and a short spike when the court returns.
- **Bars:** after a miss, R slides from about −3 to −5 SD through the judged second. After a hit it stays near calm.
- **Pixels:** after a miss, R sits at about −4 SD. But R also sags around contact on hits (to about −2 SD), which bars do not show. That narrows the gap the mark measures: about −3 SD on pixels, against about −5 on bars.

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

### The demo video

```powershell
.venv/Scripts/python.exe -m pip install -e .[demo]      # matplotlib and imageio-ffmpeg, only for the video
.venv/Scripts/python.exe demo/record.py                # 8,000 frozen steps of the typical R1 module, about 1.5 min on the GPU
.venv/Scripts/python.exe demo/render.py                # docs/media/pong_cells_bars.mp4 and .gif
```

- **The recorder** loads the checkpoint exactly as the frozen test does.
  - It plays a serve stream used neither in training nor in testing (env seed 2026).
  - It saves the module's whole com string at every step.
- **The renderer** draws only what was recorded. It needs neither torch nor the module.
- **Choosing by rule.** Both the module and the clip are chosen by rule, not picked by eye:
  - the module is the one whose frozen-test score is closest to the 4 modules' pooled score;
  - the clip is the 120 s of game time whose hit rate is closest to the whole recording's.

The noise figures:

```powershell
.venv/Scripts/python.exe demo/noise_figures.py           # 3 x 8,000 frozen steps of all 4 R1 modules (about 4 min on the GPU), then the 3 figures
.venv/Scripts/python.exe demo/noise_figures.py --replot  # redraw from the cached recording
```

- **The training figure** reads the R1 and R2 training traces, which live under `CORTEX_HEAVY_ROOT` and are not in this repository.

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
| `demo/` | Record a frozen module playing, render the demo video, and draw the noise figures |
| `docs/media/` | The demo video, its GIF excerpt, and the noise figures |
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
