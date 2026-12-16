# Cortex module — clean-room rebuild spec

**Version:** v1 (2026-12-15). Written in the frozen working repository from the code, the two reference runs' config snapshots, their logs and the reports. It replaces the v0 skeleton, which was written from the reports only.
**Final reader:** the rebuild session, in a new context, with no access to the old repository. It sees this spec and nothing else.
**Authority:** where the old code and v0 disagreed, this spec describes what the code does (marked CONFLICT in section 9). Sections 1, 7 and 11 are pre-registered and are copied unchanged from v0. Remarks about them are in the change log (10b), not in the sections.
**Clean-room rule:** values, formulas and plain language only, no code. Names in square brackets are sources, kept so the old repository can be audited. The rebuild doesn't need them.

**Identity of the reference system**
- Repository: the working repository `Cortical_experiment_rework`. It is not under version control, so there is no commit hash.
- Snapshot: the source as of 2026-12-15. Fingerprint: the first 16 hex digits of SHA-256 over the module, Pong, bench, seeding, config and device-setup sources, concatenated, are `6e44dc39cd1e7746`.
- Config hashes: bars run `e5ded3a84b87` (run `dishvalue_s300`, plan `plans/pong_dish_value.yaml`); pixel run `4c33774b70a4` (run `value_s300`, plan `plans/pong_value.yaml`). The code as of 2026-12-15 resolves both configs to these same hashes (checked).
- Both runs used the same 4 genomes: their wiring files are identical byte for byte.

**The system being rebuilt:** the final Pong configuration. That is the stage 5 module with fixed roles, the "balance v4" drive, the pilot amendments (F gain control and the critical-period maturity rule), the outlook term on the vision sheets, and active Pong with a 20-frame junk screen after every miss, on two screens: DishBrain bars and raw pixels.

**Notation:**
- "P" alone in a drive formula is the predictability term; "P sheets" and P1–P3 are the vision sheets.
- R is the drive; the fixed axon matrix is written R_ax.
- "Output lines" are the string slots holding A's logits; a cell's 16 written numbers are its "axon outputs".

**How to read this spec:** section 0 gives the whole system on one page. Sections 3 and 4 are the build. Section 5 covers the GPU, and section 6 the harness and the judging. Section 9 holds every number with its source. **Read section 10a (non-obvious details) before building:** it lists what a careful rebuild would get wrong.

---

## 0. The system on one page

- **The world.** A one-player Pong game, 84 × 84 pixels. The paddle is on the left edge and the module has three buttons: up, down and stay.
  - The ball bounces off the top, bottom and right walls. Where it meets the paddle sets its outgoing angle.
  - After a miss, the game freezes and the screen shows random pixels (the "junk") for 20 frames. Then play resumes from a new serve at the centre.
  - On the **pixel** screen the module sees the court. On the **bars** screen it sees one horizontal bar. Which bar is lit says where the ball is relative to the paddle, and its brightness says how near the ball is.
- **The module** is 342 small neural cells in fixed roles. They talk only through one flat vector of numbers, the **com string**, which every cell writes to and reads from.
  - **P sheets (214 cells):** three layers of feedforward cells that turn the frame into 3,424 "driver" numbers.
  - **F groups (80 cells in 16 groups of 5):** recurrent cells. Each predicts the next values of 64 of the drivers, given the pressed button, together with its own uncertainty.
  - **V cells (16):** recurrent critics. Each predicts the module's own coming reinforcement.
  - **A cells (32):** recurrent actors. They vote on the button.
  - **Core:** a fixed set of rules with no weights. It turns F's predictions into a scalar drive **R** and a few other "chemicals", which go back onto the string.
- **What trains what.** Every signal is made inside the module. The module receives only the frame and the button that was executed.
  - **P** learns to tell which button caused the change from one frame to the next (an inverse model), plus two terms that keep its outputs varied and decorrelated (VICReg), plus the **outlook term**: predicting from two consecutive frames the return that V is trained towards.
  - **F** learns to predict the next drivers, with a Gaussian likelihood.
  - **R** mixes curiosity and predictability. Curiosity is how much the 5 members of an F group disagree, relative to their own uncertainty, minus boredom. Predictability is how low F's error is against its long-run average.
  - **V** and **A** learn by PPO on R.
  - Gradients never cross between parts. P never gets a gradient from F, V or A.
- **What happens to the junk.** At first the junk is new. Within a few thousand steps F learns to expect large error on it, so its members stop disagreeing and curiosity stops paying. F's error on the junk stays high, so predictability stays negative. R during the junk therefore ends far below R after a hit: about −3 SD on pixels and about −5 SD on bars. The module never learns from the game's outcome; it learns only that its own drive is low during the junk.

---

## 1. What the rebuild has to show

1. **DishBrain works.** On DishBrain-style bars, with a junk screen after a miss as the only negative event, 4 modules learn to return the ball far above a die and above any parked paddle.
2. **On raw pixels with the same junk, play stays near parked-paddle level, but the modules react to the ball.** At least 2 of 4 modules play measurably better with the ball shown than hidden.
3. **The junk becomes aversive** after a brief attractive phase, with both inputs.

**Not claimed by these runs:**
- That the junk is what teaches the bars modules. A bars run without junk would be needed for that, and it isn't in this plan.
- Anything about Pokémon. That is a separate project.

---

## 2. Hard rules

- **Only pixels and the executed button reach the module.** Hits, misses, ball position and game state go to the harness for logging and judging. Nothing logged is ever fed back. The module's learning step takes exactly three things: the step number, the next frame and the executed button.
- **No bitwise match with the old runs is required.** The rebuild is judged on the statistics in section 7. A system that only works with one exact sequence of floating-point operations doesn't count. This is the GPU-noise test: if it can't survive GPU noise, it won't survive brain noise.
- **All runs on the GPU.** There is no CPU path for training runs.
- **Pass marks are fixed before any run** (section 7). Anything looked at after a run is labelled post hoc.
- **Reproduce, don't improve.** Several behaviours in section 10a look like bugs. They are part of the system that produced the references, so keep them.

---

## 3. The environment: active Pong

### 3.1 Geometry and state

- One environment step = one frame. A frame is 84 × 84, one channel, values in [0, 1]. Row 0 is the top (y grows downward), column 0 the left edge (x grows rightward).
- **Paddle:** columns 0–1 (2 px wide), 8 px tall. Its state is its top edge y_p, a float in [0, 76]. It starts at 38, centred.
- **Ball:** 2 × 2 px. Its state is the top-left corner (y_b, x_b), both floats, and its velocity (v_y, v_x). Speed is always 2 px per step.
- **Walls:** top, bottom and right reflect the ball. The left side is the paddle's column. A ball that passes it is a miss.

### 3.2 Buttons

| Index | Button | Paddle move |
|---|---|---|
| 0 | up | −3 px (towards row 0) |
| 1 | down | +3 px |
| 2 | stay | 0 |

The order matters: the module's efference copy is the one-hot vector over these indices.

### 3.3 Serve

- The ball's top-left goes to (41, 41), so its centre is at (42, 42).
- Draw u uniform on (−1, 1) and set θ = sign(u) · (20° + 40° · |u|). The serve angle is therefore uniform in [20°, 60°] from horizontal, upward or downward with equal chance.
- v_y = 2 sin θ (positive is downward) and v_x = −2 cos θ, so the ball travels towards the paddle.

### 3.4 One environment step, in order

1. **Paddle:** y_p ← clip(y_p + move, 0, 76).
2. **Ball:** (y_b, x_b) ← (y_b + v_y, x_b + v_x).
3. **Top and bottom walls:** if y_b < 0 or y_b > 82, flip v_y. Then clamp y_b to [0, 82]. The ball is clamped, not mirrored.
4. **Right wall:** if x_b > 82, flip v_x and set x_b = 82.
5. **Contact check:** runs whenever x_b < 2 and v_x < 0. It is a **hit** if y_b + 2 > y_p and y_b < y_p + 8, i.e. the ball's rows overlap the paddle's rows. Equivalently, the centres are less than 5 px apart: |(y_b + 1) − (y_p + 4)| < 5.
   - The check runs on every step the ball is in the paddle column moving left, including the step on which x_b first goes below 0. A ball can therefore be caught on any of 1 to 3 consecutive steps, and the paddle moves between them.
6. **On a hit:** off = clip(((y_b + 1) − (y_p + 4)) / 5, −1, 1).
   - Outgoing angle α = 20° + 40° · |off|.
   - Vertical direction s = sign(off): a ball below the paddle's centre goes down. If |off| ≤ 10⁻⁶, keep the sign of the incoming v_y.
   - v_y ← s · 2 sin α, v_x ← +2 cos α (rightward), x_b ← 2.
7. **Miss:** x_b < 0 and no hit on this step.
8. **Pause:** a counter holds how many junk frames remain.
   - If the counter was above 0 at the start of this step, undo steps 1–7: paddle, ball and velocity go back to their values from before this step, and hit and miss are cleared. The game is frozen and the button does nothing.
   - Then set the counter to 20 if a miss happened, otherwise to max(counter − 1, 0).
9. **Serve:** draw u on every step. It is used only for a game that missed on this step, which is re-served at once (3.3).
10. **Render** the frame (3.5). If the counter is above 0 after step 8, replace the frame with the **junk**: each pixel is independently 1 with probability 0.5, else 0, drawn fresh. The junk is drawn on every step from its own generator and used only when shown.

**A miss, step by step.** Say the miss is at step k.
- **Numbering:** in this section, "frame k" is the frame the environment renders at the end of its step k (the step taken with a_k). The module receives it in learn(k) and calls it x_{k+1} (4.13). So the module's first junk frame is x_{k+1}, its last is x_{k+20}, and its first court frame after the miss is x_{k+21}. Sections 4, 6.3 and 10a use the module's numbering.
- Frame k is already junk, and the ball has already been re-served at the centre.
- Frames k+1 to k+19 are junk, with the game frozen.
- Frame k+20 shows the court again: the new serve at the centre and the paddle exactly where it was at the miss.
- Play resumes at step k+21.

So there are 20 junk frames and 20 frozen steps. During the frozen steps the module's buttons don't move the paddle, but its efference copy still records them (see 10a, N12).

### 3.5 Screens

- **Pixels (court):** a pixel is 1 if it is in the paddle or in the ball, else 0.
  - Paddle: columns 0–1, rows round(y_p) to round(y_p) + 7.
  - Ball: rows round(y_b) to round(y_b) + 1, columns round(x_b) to round(x_b) + 1.
  - Rounding is to the nearest integer, ties to even.
- **Bars (DishBrain input):**
  - d = (y_b + 1) − (y_p + 4): ball centre minus paddle centre, positive when the ball is below.
  - Seven edges at −25, −12.5, −5, 0, +5, +12.5, +25 px. The bar index k is the number of edges ≤ d. So 0 = ball far above, 7 = far below, and bars 3 and 4 together cover −5 ≤ d < 5 ("the paddle would meet the ball now").
  - Bar k fills rows 2 + 10k to 11 + 10k (10 rows) across all 84 columns. Rows 0, 1, 82 and 83 are always dark.
  - Brightness = 0.1 + 0.9 · clip(1 − x_b / 82, 0, 1): 0.1 when the ball is at the right wall, 1.0 at the paddle's column. Every other pixel is 0.
  - The paddle is not drawn. Positions are not rounded.
- **Ball hidden** (test arm, pixel screen): the court without the ball.
- **Bars hidden** (test arm, bars screen): all zeros.
- In both hidden arms the physics, the hits, the misses and the junk screen are unchanged. The module never sees a hidden arm in training.

### 3.6 Randomness in the environment

- The serve generator is seeded from the env seed (training: 300; tests: 995, 996, 997).
- The junk generator is a separate generator, seeded with the serve generator's seed + 1.
- Both draw on every step, whatever happens. The generators' states therefore don't depend on the module's actions, and the serve stream is the same with or without the junk. Which serve a game gets depends on when it misses.
- The 4 games of a run share these generators (one draw per game per step).

### 3.7 What the harness sees (never the module)

Per game and step: hit, miss, whether the junk is shown, paddle top, ball y, ball x, the button, and whether the ball is approaching in the near half (v_x < 0 and x_b < 42, junk not shown) together with the paddle–ball centre distance.

### 3.8 Fresh serves and where the ball met the paddle

- An **arrival** is a step with a hit or a miss.
- A **fresh-serve arrival** is an arrival whose previous arrival was a miss. That miss is always more than 21 steps earlier, because of the 20-step pause. The first serve of a run or test is not counted.
- Play is judged on fresh serves only, because where a fresh serve arrives can't depend on the paddle.
- **Contact height** c = the ball's centre (y_b + 1) on the arrival step, before any re-serve. The old harness rebuilt this for a miss from the previous steps, because its logged position was already the new serve. The **upper half** is c < 42, the **lower half** c ≥ 42.

---

## 4. The module (fixed roles)

### 4.1 Parts

| Part | Cells | Each cell | Reads | Writes | Learns from |
|---|---|---|---|---|---|
| **P1 sheet** | 13 × 13 = 169 | feedforward: 144 → 100 (ReLU) → 16 | its own 12 × 12 pixel patch, stride 6 | 16 driver slots | the sheet's inverse head, VICReg and outlook terms (4.5, 4.6) |
| **P2 sheet** | 6 × 6 = 36 | 144 → 100 → 16 | a 3 × 3 block of P1 cells, stride 2 (9 × 16 = 144) | 16 driver slots | same, its own heads |
| **P3 sheet** | 3 × 3 = 9 | 64 → 100 → 16 | a 2 × 2 block of P2 cells, stride 2 (4 × 16 = 64) | 16 driver slots | same, its own heads |
| **F groups** | 16 groups × 5 = 80 | GRU (67 → 100); heads μ (64) and log σ² (64) | the group's 64 driver slots + the 3 efference slots, through the group's gates | 16 F com slots; μ and log σ² on measurement lines | its own prediction loss (4.7) |
| **V cells** | 16 | GRU (136 → 100); value head (1) | 128 sampled slots + all 8 chemicals, through its gates | 16 V com slots; 1 value line | PPO value loss (4.11) |
| **A cells** | 32 | GRU (136 → 100); logit head (3) | 128 sampled slots + all 8 chemicals, through its gates | 16 A com slots; 3 output lines | PPO policy loss through the vote (4.11) |
| **Core** | — | fixed rules | F's μ, log σ² and error (directly from F); v̄ (the value lines' mean, read by the decoder step); P's ACh (directly); the F, V and A com regions (for the regime rule, 4.8) | 8 chemicals | nothing |

- Total: 214 P + 80 F + 16 V + 32 A = **342 cells**.
- P receptive fields are 12, 24 and 36 px with strides 6, 12 and 24. Each sheet covers the full 84 px.
- The 5 cells of an F group share one index table and one gate vector. They differ only by their initial weights and by which steps they train on (bootstrap masks). The code and its reports call them "twin groups"; they are groups of 5, not pairs.
- Parameters per module: P cells 3.38 M, inverse heads 1.76 M, outlook heads about 1.75 M, F 5.09 M, V 1.15 M, A 2.30 M. The F, V and A counts include their gates, which number 7,600 in all (F 16 × 67, V 16 × 136, A 32 × 136).
- F's inputs are not gathered from the string; they are taken directly (4.7).
- **Who reads through the string and who doesn't:**
  - Through the string: P1 (the retina, from the read buffer), V and A (their 136 inputs, from the read buffer), the decoder (the output lines and the value lines, from the read buffer), and the regime rule (the F, V and A com regions, from the write buffer in learn(t), 4.8).
  - Directly from the part that made them, with no lag:
    - P2 and P3 take the lower sheet's outputs inside the same P pass (P1 → P2 → P3 on one frame);
    - F takes D_t and a_t (4.7);
    - the core takes μ, log σ², F's error and ACh straight from F and P.
  - Gathering any of these from the read buffer instead would add a one-step lag that the reference system doesn't have.

### 4.2 The com string

- **One flat float32 vector per module**, length L = 22,891, double-buffered: a read buffer and a write buffer.

| Region | Slots | Written by | Read by |
|---|---|---|---|
| retina | 7,056 (84 × 84, row-major) | the runner (the frame) | P1; V and A only through bleed |
| efference | 3 (one-hot of the executed button) | the runner | F (all 3), V, A |
| chemicals | 8 | core | V and A (all 8, always) |
| drivers | 3,424 (P1 cells row-major × 16, then P2, then P3) | P (shadow copy) | V and A. P2, P3 and F use the same values but take them directly, not from the string (4.1) |
| F com | 1,280 (80 × 16) | F | V, A |
| V com | 256 (16 × 16) | V | A |
| A com | 512 (32 × 16) | A | V, A |
| output lines (A's logits) | 96 (32 × 3) | A | the decoder; V and A only through bleed |
| value lines | 16 | V | DA rule; A only through bleed |
| measurement lines | 10,240 (80 × 64 × 2: μ then log σ² per cell) | F | nobody in the reference system. No cell may read them; the core's ERV rule takes the same μ and log σ² directly from F. (Only the opt-in limbic nucleus, off here, reads them.) |

- **Writes** go to the write buffer, into the writer's own slots.
- **Reads** gather from the read buffer.
- **A swap** exchanges the two buffers and then copies the new read buffer into the new write buffer. A slot that nobody writes before the next swap therefore keeps its value.
- There are three swaps per step, all inside the acting half (4.13): at its start, after the P pass, and after the V/A tick. The learning half writes but never swaps; its writes are published by the first swap of the next step.
- The string starts at all zeros.

### 4.3 Wiring (the genome)

All wiring is drawn once, when the module is built, from the wiring generator. It never changes during a run.

- **P1 cell (i, j)**, i, j = 0…12: pixels in rows 6i to 6i + 11 and columns 6j to 6j + 11, row-major (144 inputs).
- **P2 cell (i, j)**, i, j = 0…5: P1 cells (2i + u, 2j + v) for u, v = 0, 1, 2 (u outer, v inner), each cell's 16 outputs in order (144 inputs).
- **P3 cell (i, j)**, i, j = 0…2: P2 cells (2i + u, 2j + v) for u, v = 0, 1 (64 inputs).
- **F group:** 64 distinct driver slots drawn uniformly without replacement from all 3,424, then the 3 efference slots (67 inputs). All 5 members use the same table.
- **V cell:** 128 distinct slots drawn uniformly without replacement from the pool {efference, drivers, F com, A com} (5,219 slots). V never reads V com.
- **A cell:** 128 distinct slots drawn the same way from {efference, drivers, F com, V com, A com} (5,475 slots).
  - That gives an actor about 80 driver slots and about 48 com slots.
  - On average only about 0.07 of an actor's slots are efference slots, so most actors never read the button directly.
- **Bleed (V and A only):** each of the 128 sampled edges is independently replaced, with probability 0.02, by a slot drawn uniformly (with replacement) from the whole string minus the forbidden regions.
  - For V the forbidden regions are V com, value lines and measurement lines. For A only the measurement lines are forbidden.
  - Bleed can therefore land on retina pixels, chemicals or output lines, and can duplicate a slot. A V or A cell reads about 1–2 raw retina pixels this way.
- **Chemicals:** after the 128 sampled edges, every V and A cell appends the 8 chemical slots, so each reads 136 inputs.
- **Draw order:** F tables for all modules, then V samples, V bleed, A samples, A bleed. All 4 modules are drawn together, so a module's genome depends on how many modules are built. Always build 4 (10a, N45).
- **Forbidden wires** (assert them at build time):
  - P never reads the efference.
  - F reads only drivers and efference, never chemicals or F com.
  - V never reads V com or value lines.
  - No cell reads the measurement lines.

### 4.4 Cell internals

- **P cell:** h = ReLU(W1 x + b1) (100 units), y = W2 h + b2 (16 outputs).
  - Each cell has its own weights.
  - All cells of a sheet start as copies of one template, drawn per module, and drift apart as they learn from different inputs.
  - Each sheet has a **live** copy, which learns, and a **shadow** copy, which is what the string and every other part see (4.5).
- **Recurrent cell (F, V, A):** u = g ⊙ x (gated input), then a standard GRU step with 100 hidden units (PyTorch's GRUCell, gate order reset, update, new):
  - r = σ(W_ir u + b_ir + W_hr h + b_hr);
  - z = σ(W_iz u + b_iz + W_hz h + b_hz);
  - n = tanh(W_in u + b_in + r ⊙ (W_hn h + b_hn));
  - h′ = (1 − z) ⊙ n + z ⊙ h.
  - Heads are linear on h′: F has μ (64) and log σ² (64, hard-clamped to [−6, 2]); V has value (1); A has logits (3).
- **Axon (F, V, A):** y = a ⊙ (R_ax h′) + c (16 axon outputs).
  - R_ax is a fixed 16 × 100 matrix with orthonormal rows, drawn per cell. It is never trained.
  - a (starting at 1) and c (starting at 0) are set only by homeostasis (4.9), never by gradient.
- **Gates (F per group, V and A per cell):** g = 0.05 + 0.95 σ(γ), one gate per input edge, γ starting at +2 (g ≈ 0.89).
  - Gates are trained by the owner's loss at 0.1 × the owner's learning rate, plus a cost of 0.001 · mean_j σ(γ_j) per gate vector.
  - They hardly move in practice (10a, N38).
- **Hidden states** start at zero and are never reset during a run.

### 4.5 P sheets: learning

Every step, in the learning half (4.13, step 8), using the transition x_t → x_{t+1} and the executed button a_t:

- **Inverse term:** a per-sheet head (not per cell) reads all of the sheet's live outputs on x_t and on x_{t+1}, concatenated (2 × n_s × 16 inputs: 5,408 for P1, 1,152 for P2, 288 for P3).
  - The head is 256 ReLU units, then 3 logits. The term is the cross-entropy with a_t.
  - It uses only the current transition (a batch of one), at full precision.
  - For P2 and P3, the live sheet runs on its inputs at both frames, so the gradient flows through both halves.
    - At t, its input is the lower sheet's part of the published drivers D_t (the shadow outputs used for acting).
    - At t+1, its input is the lower sheet's shadow outputs on x_{t+1}.
    - Neither input carries a gradient into the lower sheet.
- **VICReg terms:** sample 64 random consecutive frame pairs (128 frames) from the frame buffer. Each pair's first frame is drawn uniformly, with replacement, from every frame that has a successor in the buffer (the replay generator), independently per module. A pair may straddle a resume; the buffer is restored and simply continues. Run the lower sheets' shadow copies to get each sheet's inputs, then the sheet's live copy.
  - **One sample per module per step, shared by its three sheets.** P1 runs its live copy on the 128 frames; P2 runs its live copy on P1's shadow outputs on those same frames; P3 on P2's shadow outputs, which come from P1's shadow outputs.
  - Var = mean over the sheet's cells and 16 outputs of max(0, 1 − √(var + 10⁻⁴)), with var the unbiased variance over the 128 frames.
  - Cov = mean over cells of (sum of the squared off-diagonal entries of the cell's 16 × 16 covariance over the 128 frames, unbiased) / (16 · 15).
  - These terms run only once the buffer holds at least 64 transitions. Before that, the inverse term is the whole loss.
- **Term normalisation:** each term is divided by its own running mean. The mean is an EMA with rate 0.999 (mean ← 0.999 · mean + 0.001 · value), set to the term's first value.
  - **The divisor is max(mean, 10⁻⁴).** The floor acts on the divisor only; the stored EMA keeps its unfloored value. A term that sits near 0 for a long time (the Var hinge can, once every output's SD is above 1) drags its EMA below 10⁻⁴; when the term comes back, it is divided by 10⁻⁴ until the EMA climbs past the floor.
  - Each step the mean is updated with this step's value first, then used as the divisor.
  - The divisor carries no gradient. On the first step each term is therefore exactly 1, but its gradient is not zero.
  - Sheet loss = inverse/mean + Var/mean + Cov/mean (+ outlook/mean, 4.6). All weights are 1.
  - The total is summed over sheets and modules. No term reaches another sheet or another module.
- **Frame buffer (FIFO):** the last 4,096 transitions, kept as 4,097 consecutive frames stored as 8-bit integers (round(255 · x)). Replayed frames are therefore quantised; the current transition isn't. Each new frame is pushed before the minibatch is drawn.
- **Optimiser:** one Adam step per sheet per step, for the cells, the inverse head and the outlook head, at learning rate 10⁻⁴ × m_s. Here m_s is the sheet's critical-period multiplier, which differs per module.
- **ACh and the critical period** (per sheet, per module), from this step's inverse term CE:
  - Fast EMA f ← 0.99 f + 0.01 CE and slow EMA s ← 0.998 s + 0.002 CE, both set to the first CE.
  - ACh = (f − s) / max(s, 10⁻⁸): the relative jump in the inverse loss. The ACh chemical is the mean over the three sheets.
  - **Jump:** if ACh > 0.2, then m_s ← min(1, 1.01 m_s).
  - **Otherwise, close:** if the sheet is mature, and not improving, and its parent sheet allows it, then m_s ← max(0.05, 0.9995 m_s).
    - Mature: s < 0.9 · ln 3 (the inverse loss is below 90% of chance), or t ≥ 50,000 (pilot amendment).
    - Not improving: (s − f) / s < 0.01.
    - Parent allows: for P2 and P3, the sheet below has m ≤ 0.5. P1 has no parent condition.
  - Otherwise m_s is unchanged. m_s starts at 1.
  - All three sheets are updated at once. The parent check uses the lower sheet's m from before this step's update.
  - There is one set of EMAs, ACh and m per (module, sheet). The term means are kept per (module, sheet, term).
- **Shadow:** after the optimiser step, shadow ← 0.9998 · shadow + 0.0002 · live, a 5,000-step time constant. The shadow starts equal to the live copy.

### 4.6 The outlook term (on in both runs)

- **What it learns:** each P sheet also predicts the module's coming reinforcement from its own outputs on two consecutive frames.
  - The target is the return V is trained towards: R̂_t = GAE advantage + v̄_t, with γ 0.99 and λ 0.95. That is about 100 × a forward running average of R.
  - P is trained to **predict** this target, never to raise V's output.
- **Head (per sheet, per module):** the sheet's live outputs on frames x_{t−1} and x_t, concatenated (same widths as the inverse head), then 256 ReLU units, then 1 output.
- **Targets:** at every PPO update (4.13, step 3) the 128 returns of the rollout are handed to P, each tied to the frame x_t of its step.
  - **Standardisation per module:** with batch mean m_b and population variance v_b of the 128 returns, and rate r = 1 − 0.999¹²⁸:
    - v ← (1 − r) v + r (v_b + (m_b − m)²), then m ← (1 − r) m + r m_b.
    - The first rollout sets m = m_b and v = max(v_b, 10⁻⁶).
    - Target y = clip((R̂ − m) / max(√v, 10⁻³), −5, 5).
  - The standardised targets go into a ring buffer of 4,096 entries, each with the frame-buffer id of its frame x_t. A stored target is never re-standardised later.
  - The normaliser is updated with the rollout first, then applied to it.
- **Replay:** a target is usable only while both its frames, x_{t−1} and x_t, are still in the frame buffer. The target for step 1 is never usable, because no frame comes before the first.
  - Each step, once at least 32 targets are usable, draw 32 of them uniformly with replacement.
    - The same 32 ring positions serve all 4 modules and all 3 sheets of each module: one draw per step in all. Frames enter the buffer in step across modules, so the ids line up; each module uses its own frames and targets.
  - Run the lower sheets' shadow copies on both frames, then the sheet's live copy and the head.
- **Loss:** mean squared error to y, divided by its own running mean (EMA rate 0.999, set by the first value; the divisor is floored at 10⁻⁴ and the stored EMA is not, as in 4.5), weight 1, added to the sheet's loss.
- **Gradient:** stays inside the sheet and its head. V, F and A get nothing from it, and it gets nothing from them.
- **Optimiser:** the head has its own Adam at 10⁻⁴ × m_s. Its step counter starts at the head's first step (about step 129), so its bias correction starts fresh then.
- **Generators:** the head's initial weights and the replay draws have their own random generators (both on the CPU), created after everything else. Turning the term on therefore changes no other initial weight or random draw.
- **Logged (harness only):** each sheet's outlook on the last two published driver vectors, and each sheet's outlook loss.

### 4.7 F groups: learning

Every step, after P (4.13, step 9).

- **Gain control (pilot amendment):** F sees and predicts gain-controlled drivers, not raw ones.
  - For every driver slot keep a lagging mean and a spread. With β = 1 − 1/5000 and n the number of updates so far:
    - mean_raw ← β mean_raw + (1 − β) D_t, and mean = mean_raw / (1 − βⁿ).
    - var_raw ← β var_raw + (1 − β)(D_t − mean)², and spread = √(var_raw / (1 − βⁿ)). The mean here is the one just computed: updated with D_t and bias-corrected.
  - Floor the spread at max(0.1 × the median spread over all 3,424 slots of that module, 10⁻⁴).
    - The median is taken over the unfloored spreads. With an even count it is the lower of the two middle values.
    - n counts updates from 1, so the first update divides by (1 − β).
  - Then Z = clip((D − mean) / spread, −5, 5).
  - The statistics are updated with D_t before use, and the same statistics normalise both the input D_t and the target D_{t+1}. Nothing from t+1 enters them.
- **Bootstrap mask:** one Bernoulli(0.8) draw per cell per step (a CPU generator, in module-then-cell order). Masked-in cells take an optimiser step this step.
- **Inputs are taken directly, not gathered from the string.** F's 67 inputs are its group's 64 entries of Z_t (the gain-controlled D_t) and the one-hot of **a_t, the button of this step**.
  - At this point a_t is only in the string's write buffer; the read buffer still holds a_{t−1}. Don't read F's button from the read buffer.
  - The wiring table's efference slots only say that F reads all 3 button slots.
- **Forward:** every cell (masked or not) steps its GRU on these inputs, gated by the group's gates, and outputs μ and log σ² for the group's 64 entries of Z_{t+1}.
  - log σ² is hard-clamped to [−6, 2]: values outside are set to the bound, with zero gradient there.
  - Every cell's hidden state advances, and is **detached after each step**. F trains one step at a time, with no backpropagation through time.
- **Loss per cell:**
  - Steps t < 5,000: mean over the 64 entries of (μ − y)².
  - Later: mean over the 64 entries of 0.5 · (log σ² + (y − μ)² · e^(−log σ²)).
  - The target y is detached.
- **Update:** total = sum of the masked-in cells' losses + 0.001 × sum over groups of mean_j σ(γ_j).
  - Masked-in cells take an Adam step (lr 10⁻⁴).
  - A group's gate vector takes an Adam step (lr 10⁻⁵) if any of its members was masked in.
  - Each cell and each gate vector has its own Adam step counter. A masked-out cell's weights, moments and counter don't change.
- **Outputs:** μ and log σ² from this forward pass, made **before** the optimiser step, go to the measurement lines and the core. The cell's axon output goes to F com.
- **F's error** for the drive: e = mean over all 80 cells (masked or not) of mean over the 64 entries of (μ − y)². It is measured in gain-controlled units.

### 4.8 The core

All core state is kept per module, in float64.

- **Normaliser N(α):** for an input x,
  - δ = x − m; m ← m + (1 − α) δ; v ← α v + (1 − α) δ²;
  - z = clip((x − m) / max(√v, 10⁻⁸), −5, 5), using the updated m.
  - Unless stated otherwise it starts at m = 0, v = 1.
- **ERV (curiosity raw):** for each group, per target entry d (64):
  - dis = unbiased variance of μ over the 5 members (divide by 4);
  - S = mean over members of σ = exp(0.5 · log σ²);
  - term = dis / (S + 10⁻⁸).
  - erv_g = mean over d of term. raw = mean over the 16 groups.
- **NORM:** norm = z of raw under N(0.99).
- **Every running statistic of the core updates from step 1.** That covers NORM, the boredom EMAs, the fast error z, strain, the slow P, DA and the regime. Only the outputs are gated by the warm-ups: bore is forced to 0 before t = 5,500, and TEMP is held at 1 before t = 150.
- **Boredom (learning progress):** fast EMA f ← 0.99 f + 0.01 raw and slow EMA s ← 0.998 s + 0.002 raw, both starting at 0.
  - For t ≥ 5,500: bore = σ(−5 · (f − s) / (s + 10⁻⁸)). Before that, bore = 0.
  - bore > 0.5 means curiosity is falling.
- **Temperature:** starts at 1.
  - For t ≥ 150: if bore > 0.5, TEMP ← min(1.5, 1.005 TEMP); otherwise TEMP ← max(1.0, 0.998 TEMP).
  - The decoder at step t + 1 uses the value updated at step t.
- **Drive ("balance v4"):**
  - C = norm − 0.3 · bore.
  - **Fast error z:** z_f = z of e under N(0.99), with its own state.
  - **strain:** s_t = σ(z_f); strain ← strain + r · (s_t − strain), where r = 1/20 if s_t > strain, else 1/500. strain starts at 0.
  - **Slow error z ("slow P"):**
    - On the first step its mean is set to e and its variance to 0, so z = 0.
    - On later steps, with n the number of earlier steps, it runs N(α_n) with α_n = min(0.9999, n / (n + 1)).
    - So it is an exact running mean for about the first 10,000 steps, then an EMA with α = 0.9999.
    - Its variance follows the same N(α_n) formula, which is **not** an exact running variance: at n = 1 it gives 0.5 δ². Follow the formula; it is what ran.
  - P = −z_s.
  - λ_eff = clip(0.5 + 0.3 · (strain − bore), 0, 1).
  - **R = (1 − λ_eff) · C + λ_eff · P.**
- **DA:** δ_{t−1} = R_{t−1} + 0.99 · v̄_t − v̄_{t−1}, written one step late, and 0 on the first step. Nothing learns from it; it is only an input to V and A.
- **Regime and inhibition:**
  - The F, V and A com regions together hold 2,048 values y_j. F com is this step's; V and A com are from this step's acting half.
  - Keep EMAs (rate 0.99) of each y_j's mean and variance, and of the population mean p = mean_j y_j, each in the normaliser's form: δ = y − m_old; m ← m + 0.01 δ; v ← 0.99 v + 0.01 δ². The first step sets the means to the current values and the variances to 0.
  - χ² = var(p) / max(mean_j var(y_j), 10⁻¹²).
  - Inhibition I ← clip(I + 0.001 · (χ² − 0.05), 0, 1), starting at 0.
  - When V and A read an F, V or A com slot, they subtract I × that region's mean.
    - The mean is the plain mean of the region's values, computed in learn(t) and used in act(t + 1).
    - It applies to every edge that lands in a com region, bleed edges included.
    - The stored PPO inputs are taken after the subtraction, before the gates.
  - In both reference runs χ² ≈ 0.0005, so I stays 0 throughout (10a, N37).
- **Chemicals, in slot order:**
  1. R;
  2. NORM;
  3. NE (= bore);
  4. TEMP (the temperature for the next act);
  5. DA;
  6. ACh (the mean of the 3 sheets);
  7. χ²;
  8. STRAIN.
  They are written as float32.

**What this drive did, as measured in the reference runs:**
- strain sat at 0.71–0.78, so λ_eff was about 0.72 before boredom switched on (t < 5,500) and about 0.53–0.62 after.
- In the earlier balance runs (v3–v5), C and P correlated at −0.82 to −0.91, because curiosity and error-predictability are nearly the same signal with opposite signs (PONG_FINDINGS F3). This wasn't re-measured in the reference runs.
- R in the 20 steps from a miss, against the 20 steps from a hit, in SD of calm play:
  - in the first 5,000-step block: bars −8 to −11, pixels −14 to −19;
  - over 400–500k: bars −4.5 to −5.3, pixels −2.9 to −3.3.

### 4.9 Homeostasis (intrinsic plasticity)

- For each of the **16 axon outputs** of every F, V and A cell (the outputs written to F com, V com and A com), after each step, using the output's actual value y (with a and c applied). Homeostasis never touches A's logits, V's value or F's μ and log σ²:
  - δ = y − m, with m from before this step; m ← m + 0.001 δ; v ← 0.999 v + 0.001 δ², with the same δ (from the old m). They start at m = 0, v = 1;
  - a ← clip(a · (1 + 0.001 · (1 / max(√v, 10⁻⁶) − 1)), 0.1, 10), using the updated v;
  - c ← c − 0.001 · m (the updated m).
- P cells have no homeostasis.

### 4.10 Decoder

- z = the mean over the 32 actors of their 3 logits (a mean, not a sum).
- π = softmax(z / TEMP). Sample a ~ π with the acting generator.
- **Always sampled, never the argmax:** in training and in the frozen test alike (6.2). There is no greedy mode.
- Store log π(a).
- The decoder has no weights.

### 4.11 V and A: PPO on R

- **Rollout:** 128 steps per module. Each stored step holds:
  - V's and A's gathered inputs, ungated;
  - their hidden states before the step's tick;
  - the button a_t, log π(a_t), TEMP_t;
  - v̄_t = the mean of the 16 V values at the step;
  - r_t = R_t.
- **There are no terminal states.**
- **GAE:** δ_i = r_i + 0.99 · v̄_{i+1} − v̄_i, with the last step's v̄_{i+1} being the bootstrap (4.13, step 3).
  - Â_i = δ_i + 0.99 · 0.95 · Â_{i+1}, and the return target is R̂_i = Â_i + v̄_i.
- **Update:** 4 epochs. Each epoch draws a fresh random permutation of the 128 steps and splits it into 4 minibatches of 32. One permutation serves all 4 modules.
- **Each minibatch:**
  - Recompute every V and A cell for one step, from the stored inputs and hidden states, with the current weights and gates. There is no backpropagation through time; everything upstream is data.
  - **Policy:** recompute the vote's log-probabilities at the stored TEMP.
    - ratio = exp(log π_new(a) − log π_old(a)).
    - Advantages are normalised per minibatch, separately per module: (Â − mean) / (std + 10⁻⁸), with the unbiased std.
    - L_π = −mean(min(ratio · Â, clip(ratio, 0.8, 1.2) · Â)).
    - Entropy H = the entropy of the tempered vote distribution π (at the stored TEMP), averaged over the minibatch.
  - **Value:** L_V = sum over the 16 V cells of the mean over the minibatch of 0.5 · (v_i − R̂)². Each V cell regresses on its own; there is no value clipping.
  - **Gate cost** = 0.001 × (sum over V cells + sum over A cells) of mean_j σ(γ_j).
  - **Loss** = L_π − 0.01 · H + 0.5 · L_V + gate cost, summed over modules.
  - **Gradient clipping:** each V or A cell's gradient, taken over all of that cell's GRU and head parameters as one vector, is scaled to an L2 norm of at most 0.5, i.e. multiplied by min(1, 0.5 / (‖g‖ + 10⁻⁶)). Gates are not clipped.
  - **Step:** Adam steps for V and A (lr 2.5 × 10⁻⁴) and their gates (lr 2.5 × 10⁻⁵).
- **Gradient paths:**
  - A V cell's value loss reaches only that V cell and its gates.
  - The policy loss reaches every actor through the mean vote, and never reaches V.

### 4.12 Optimisers

| Group | Adam lr | Step counter | Other |
|---|---|---|---|
| P cells, inverse head, outlook head (per sheet) | 10⁻⁴ × m_s (per module) | one per optimiser | none |
| F cells | 10⁻⁴ | per cell; only masked-in cells step | none |
| F gate vectors | 10⁻⁵ | per group | steps if any member stepped |
| V cells, A cells | 2.5 × 10⁻⁴ | one per optimiser | per-cell gradient clip 0.5 |
| V gates, A gates | 2.5 × 10⁻⁵ | one per optimiser | no clip |

All of them use β = (0.9, 0.999), eps 10⁻⁸, no weight decay and standard bias correction.

### 4.13 Step order

The runner loop is: act → environment step → learn, for t = 1, 2, …

**The module's reset** does exactly three things with a first frame x_1:
1. writes it into the retina region of the write buffer;
2. makes it the module's current frame x_t;
3. pushes it into the frame buffer.

It resets nothing else: no hidden state, no statistics, no rollout.

**Start of a run:**
- The environment resets and renders frame x_1.
- The freshly built module is reset with x_1. Its hidden states, the string and the core's running statistics are at their starting values, because the module was just built.

**act(t):**
1. **Swap.** This publishes the frame x_t, the efference of a_{t−1}, the chemicals, F com and the measurement lines, all written by learn(t − 1) (or the reset).
2. **P pass**, with the shadow weights and no gradient: P1 reads the retina, then P2 reads P1's outputs, then P3. The result is D_t (3,424 values). Write it to the drivers, then swap.
3. **If the rollout holds 128 steps:**
   - Run a V-only tick: gather V's inputs now (with the same inhibition subtraction and gates as a real tick) and run V's current weights from V's current hidden state. Don't advance the hidden state and don't write anything. The mean of its values is the bootstrap.
   - Compute GAE.
   - If the outlook term is on: hand the 128 returns, with their frames, to P (4.6).
   - Run the PPO update (4.11) and clear the rollout.
4. **V/A tick:**
   - V and A gather their 136 inputs from the read buffer. These are the drivers of x_t (no lag); F com, the chemicals and the efference of a_{t−1} (one step late); and V com and A com from act(t − 1).
   - Apply the inhibition subtraction (zero in practice) and the gates, then step the GRUs.
   - Write V com, A com, the value lines and the output lines, then swap.
5. **Decoder:** read the output lines just written and sample a_t (4.10). v̄_t = the mean of the value lines.
6. **Keep for learning:** the gathered inputs, the hidden states before the tick, a_t, log π(a_t), v̄_t, TEMP_t and the frame-buffer id of x_t. Then advance the V and A hidden states.

**Environment step** with a_t (3.4) → frame x_{t+1}, plus information for the harness only.

**learn(t, x_{t+1}, a_t)** writes only to the write buffer:

7. Write one-hot(a_t) to the efference slots and x_{t+1} to the retina slots.
8. **P (4.5, 4.6):**
   - Run the shadow pass on x_{t+1}, **before** this step's shadow update. That gives D_{t+1}, F's target, made by the same weight version as D_t.
   - Push x_{t+1} into the frame buffer.
   - Compute the losses and take the Adam steps.
   - Update ACh and m_s.
   - Update the shadows.
9. **F (4.7):** gain-control update with D_t, then the forward pass, the loss and the masked Adam steps. Write μ and log σ² to the measurement lines and the axon outputs to F com.
10. **Core (4.8):** ERV from this step's pre-update μ and σ, then NORM, boredom, TEMP, R_t, DA, and regime and inhibition. Write the 8 chemicals.
11. **Rollout:** store step t with r_t = R_t. R_t is the reinforcement for a_t; it was made from F's error on x_{t+1}.
12. **Homeostasis (4.9)** on F's outputs from this step and on the V and A outputs from act(t).
13. x_t ← x_{t+1}.

Two consequences of this order:
- The first PPO update runs at act(129).
- At a rollout boundary the rollout is full, not empty, so a checkpoint must store it.

### 4.14 Random generators and initialisation

- **Named generators, one set per run,** seeded from the run's genome seed (300) and shared by its 4 modules:
  - initialisation, wiring and bootstrap masks, on the CPU;
  - acting (the decoder), replay (VICReg pair sampling) and PPO permutations, on the GPU;
  - the outlook head's init and its replay sampler, on the CPU (4.6).
- **Each draw serves all 4 modules at once:** one call draws a block holding every module's values, module by module. The PPO permutation and the outlook replay draw are single draws that all 4 modules share. Module i's draws therefore depend on how many modules are built (10a, N45). This matters only for reproducing the old numbers bitwise, not for the statistics.
- In the old code each was seeded from the first 8 bytes (little-endian, top bit cleared) of SHA-256 of the text "300:<name>". The outlook head's init and its replay sampler use "300:p_value_init" and "300:p_value_replay", and are created last.
- **Environment generators** are seeded the same way:
  - The serve generator uses "<env seed>:env" (training "300:env"; tests "995:env" and so on), with no offset in the frozen test.
  - The junk generator gets that derived seed + 1.
  - The game's reset serves once, which takes one draw per game.
  - The die arm's generator is "<env seed + 1000>:act", e.g. "1995:act".
- A bitwise match isn't required. What matters:
  - every part draws from its own generator;
  - the serve and junk generators draw every step;
  - turning the outlook term on leaves every other initial weight and draw unchanged.
- **Initial weights** (PyTorch's default bounds):
  - Linear layers: W and b uniform in ±1/√fan_in. This covers P cells (fan_in 144, 144 or 64 for layer 1, 100 for layer 2), the inverse and outlook heads, and the heads of F, V and A (fan_in 100).
  - GRU weights and biases: uniform in ±1/√100.
  - Axon matrices R_ax: orthonormal rows from a QR decomposition of a Gaussian matrix.
- All P cells of a sheet start from one template drawn per module. F, V and A cells are drawn independently. The 4 modules have independent weights.
- The old draw order on the initialisation generator was: P sheets (P1, P2, P3), inverse heads, F, V, A. This only matters for a bitwise match.

### 4.15 The pilot amendments, located

Both are on in both runs.
- **F gain control:** 4.7.
- **Critical-period maturity rule:** 4.5. A sheet may close only once its slow inverse loss is below 0.9 × chance, or after step 50,000.

Without them the module is the stage 5 module. They are part of the reference system.

---

## 5. GPU implementation

This section records what the working code does. The rebuild keeps the working solution; it doesn't redesign it.

- **Software (G1):**
  - Python 3.12.8.
  - PyTorch 2.11.0, CUDA 12.8 build, cuDNN 9.19.
  - NVIDIA driver 572.61.
  - Windows 11 (build 26300).
  - GPU: GTX 1650, 4 GB.
- **Precision (G2):**
  - float32 for every weight, activation, optimiser moment and the string.
  - The core's running statistics are float64.
  - The frame buffer is 8-bit.
  - TF32 is switched off explicitly for matrix multiplies and cuDNN, because ERV lives near 10⁻³.
  - There is no mixed precision and no autocast.
- **Determinism (G3):**
  - The deterministic-algorithms mode is off, and the cuDNN benchmark flag is left at its default.
  - There are no convolution layers; everything is batched matrix multiplication.
  - Runs were repeatable from a checkpoint in practice: two resumes of the same checkpoint logged the same first lines. No bitwise guarantee on the GPU is claimed or needed.
  - The test suite runs whole modules on the CPU under a guard that makes any use of a global random generator raise.
- **Batching (G4):**
  - One process holds the run's 4 modules. Every tensor has a leading module dimension, then a cell dimension.
  - Each role's parameters live in one flat tensor of shape (modules × cells × parameters), viewed as matrices for each pass.
  - All cells of a role run in one batched matrix multiply over (modules × cells) small matrices. Weights are stored input-major, and the bias is added inside the multiply.
  - There is no Python loop over cells or modules inside a step.
  - P1's patches are a strided window view of the frame, equal to its index table.
  - Reading the string is one gather per role, with per-module index tables offset by module × L.
- **Batched Adam (G5):** PyTorch's fused Adam kernel, applied to a list of views.
  - F and its gates use one view per cell or group, so masked-out cells are simply left off the list, and each view has its own step counter.
  - The other roles use one view per module, with one shared counter.
  - P's per-module learning-rate scale is applied by calling the kernel once per module.
  - Per-cell gradient clipping happens before the kernel.
  - A reference path with per-step bias-correction tables exists but did not run.
- **Compilation (G6):** no compile, no CUDA graphs, no custom kernels.
- **Memory (G7),** measured 2026-12-15 with 4 modules and the outlook term on (the same on both screens):
  - 0.95 GB allocated after building;
  - peak 1.32 GB allocated and 1.49 GB reserved by PyTorch, plus the CUDA context.
  - Two runs fit on the 4 GB card at once. Three ran out of memory.
- **Speed (G8),** in steps per second for 4 modules:

| Configuration | Alone on the card | Source |
|---|---|---|
| bars, outlook off | 15.2 (median) | run log, plans/pong_dish.yaml |
| bars, outlook on | 11.6 | measured, 2,000 steps, 2026-12-15 |
| pixels, outlook on | 11.1 (median); 12.0 early | run log; measured |
| a training run sharing the card with another training run | about 6.3 (median) | the bars+outlook run's log |
| frozen test (learning off) | about 18 when sharing | reports |

  - Per step, P's learning takes about 63 ms of about 86 ms. F takes about 10 ms; acting takes under 5 ms.
- **Machine notes (G9):**
  - Windows. Heavy outputs (checkpoints of about 0.94 GB each, per-step traces) go on a second drive.
  - Long runs are launched detached and stopped by a stop file, which is checked every 100 steps and lets the run finish cleanly with a checkpoint.
  - Checkpoints are written to a temporary file and then renamed.
  - On Windows another process (a status reader, the indexer, an antivirus scanner) can lock a small progress file and make the rename fail. That killed one reference run at step 420,000. The fix: retry 5 times with growing waits, then skip that update.
  - 2 CPU threads per process.

---

## 6. Harness and judging

### 6.1 Training runs

- **Modules:** 4 per run, built together from genome seed 300. Each has its own wiring and weights (4.3, 4.14). There are 4 games, one per module, and the training serve stream comes from env seed 300.
- **Junk from step 0, in one piece.** There is no quiet phase.
- **Run length:** R1 500,000 steps, R2 600,000 steps (section 7). "The 500k checkpoint" is the full state after learn(500,000).
- **Checkpoints:** every 50,000 steps. The reference runs used 100,000; either works, as long as the 500k checkpoint exists.
  - A checkpoint holds the full module state: live and shadow weights; every optimiser's moments and counters; m_s, the ACh EMAs and the term means; the frame buffer and its push counter; the outlook targets, their ring position and their normaliser; F's gain-control statistics; the core's state; the homeostasis state; all hidden states; both string buffers; the rollout and the frame ids of its steps; the last driver vector; and every generator's state.
  - The last driver vector is the D_t of the checkpoint's last act. After a resume it is used only to log the outlook on the first step. F never reads a stored driver vector: it always takes the D_t that act(t) has just made (4.7, 4.13).
- **Resume (what the old code did; do the same):**
  - Restore the full module.
  - Start a **fresh game**: paddle centred, a new serve, no pause. Reseed its serve generator with (the env seed's derived seed + t₀) and the junk generator with that + 1, where t₀ is the checkpoint's step.
  - Don't reset the module: it keeps its own last frame, so its first transition after a resume jumps into the fresh game.
  - Set aside the logged rows and trace chunks past t₀ from the killed attempt.
  - This is **not** a replay of the uninterrupted run. It is a fixed, repeatable continuation.
- **Logs (harness only):**
  - a per-step trace of every module metric and the game's state, in 20,000-step chunks;
  - a hit-against-miss summary every 5,000 steps (6.3);
  - game counts every 1,000 steps (hits, misses, fresh serves by half, where the paddle waits when play resumes, the button mix);
  - a console line every 1,000 steps.
  - None of this is fed back.

### 6.2 Frozen test (learning off)

- **Env seeds** 995, 996 and 997, never used in training. 40,000 steps per arm per seed.
- **Each (seed, arm) pair starts from the checkpoint afresh.** Arms and seeds don't carry state from one to the next:
  - Restore the full module state from the checkpoint file.
  - Switch learning off: no weight updates in P, F, V or A, and none in the gates. P's shadow, critical period and ACh are frozen at their checkpoint values. The rollout fills and is cleared without an update.
  - **Everything else keeps running:** hidden states, F's gain-control statistics, the core's normalisers, boredom, temperature and strain, homeostasis (a and c), and the regime rule.
  - **The module chooses its button exactly as in training:** a ~ softmax(z / TEMP), sampled with the acting generator, never the argmax. The generators are restored from the checkpoint with everything else, so every (seed, arm) pair starts from the same acting stream.
  - Call the module's reset (4.13: frame only) with the first frame of a fresh game on that seed, and continue the step counter from the checkpoint's step. Hidden states, the core's state, homeostasis and the rest continue from their checkpoint values.
- **Arms:**
  - screen shown;
  - screen hidden (ball hidden or bars hidden);
  - a fair die: uniform over the 3 buttons, from its own generator, 4 independent dice;
  - **108 parked paddles:** 27 target heights × 4 copies. The targets are the paddle tops a paddle can hold exactly: 2, 5, …, 74 (38 + 3k for k = −12 … 12), plus 0 and 76. A parked paddle presses up if y_p > target + 0.5, down if y_p < target − 0.5, otherwise stay.
- **Environments:** each arm runs in its own freshly built environment on the seed: 4 games for the module arms and the die, 108 for the parked paddles. The serve generator draws once per game per step, so the parked arm's serve stream differs from the module arms'. That is expected; the comparison is statistical.
- **Count** fresh serves only, with the exact contact rule (3.4 step 5, 3.8).
- **Best parked paddle, out of sample:** for each seed, take the target with the best pooled fresh-serve rate on the other two seeds (its 4 copies pooled) and use its result on this seed, again with its 4 copies pooled.
  - Pool those hits and serves over the 3 seeds; that is the n in R1.1's z-test.
  - Ties go to the lowest top edge.
- **Which arm the marks read:** R1.1–R1.3 and R2.1 use the shown arm, per module pooled over the 3 seeds; "hidden" is used only for shown − hidden. The 600k test reported for R2 uses this same protocol.
- **"Where each module waits"** (reported only): the paddle's top edge on the first step of play after each junk screen, given as the median and quartiles per module, with the bounce rate per court half.
- **Statistics:** the two-proportion z-test.
  - p = (h₁ + h₂) / (n₁ + n₂); se = √(p (1 − p) (1/n₁ + 1/n₂)); z = (h₁/n₁ − h₂/n₂) / se.
  - Per module, the 3 seeds are pooled. The pooled-over-modules figure sums every module's hits and serves.
- **Court halves:** by contact height (3.8). Upper is c < 42, lower is c ≥ 42.

### 6.3 Junk-aversion measure (used by marks R1.4 and R2.2)

Computed from the training trace for each module, in 5,000-step blocks:
- **Calm play:** steps at least 60 steps after the most recent miss. Steps before the first miss count as calm. Take the mean and SD of R over the block's calm steps.
- **Events:** every hit and every miss in the block whose whole span, lags −10 to +59, fits inside the trace.
- **"During" window:** lags 0 to 19 from the event step, where lag 0 is the event step itself. For a miss this is the junk screen; for a hit, the ball leaving the paddle.
  - **This is the window section 7 means by "the 20 steps after a miss / after a hit". It is the judged window.**
  - Trace alignment: row t holds R_t (made in learn(t)) and the hit or miss of the environment step taken with a_t. On a miss at step k, R_k is already made from F's error on the first junk frame x_{k+1}.
- Average R over each event's window, then over the events of each kind, and express it in SD from calm play: (mean − calm mean) / calm SD.
- **Aversion** = (miss value − hit value), in SD.
- The figure for 400–500k is the mean of the 20 block values. R1.4 and R2.2 pass for a module if that figure is below −1.
- Reference values over 400–500k:
  - bars: −4.5, −5.3, −4.8 and −4.6;
  - pixels: −3.3, −3.1, −2.9 and −2.9.
- The same machinery reports a "before" window (lags −10 to −1) and a later window (lags 20 to 59, which the old instrument labelled "after"). Neither is judged. Don't confuse that label with section 7's wording.
- **Details:**
  - The calm SD is the population SD (divide by n).
  - "Most recent miss" is searched back across block boundaries.
  - The old harness wrote one summary at every multiple of 5,000 steps (t = 5,000, 10,000, …). Each summary covered the events and calm steps from t − 5,059 to t − 60: the block shifted back by 60 steps so that every window is complete.
  - The 400–500k figure is the mean of the 20 summaries at t = 405,000 … 500,000. Unshifted blocks give practically the same figure; either is acceptable.
  - **Empty blocks:** if a block has no qualifying miss, no qualifying hit, or no calm step for a module, that module's value for the block is undefined (the old instrument wrote it as null). Leave the block out and average over the blocks that have a value. If none of the 20 blocks has one, the module fails the mark. This never happened in the reference runs: every block had at least 3 misses and 6 hits per module.

### 6.4 Environment calibration

Run this before any training. It takes minutes and involves no learning. The rebuilt environment must match these numbers before anything else runs. They come from the old environment: seeds 995–997, 40,000 steps each, fresh serves, exact contact rule.

| Player | Fresh serves bounced |
|---|---|
| Fair die (4 dice) | 13.0–15.5% per die, 3 seeds pooled (11–18% per die per seed) |
| Best parked paddle | 22.6–23.9% per seed; best top edge 11 px on every seed |
| Parked, top edge 5–20 or 56–71 px | 18–24% |
| Parked mid-court, top edge 32–44 px | 0% |
| Any parked paddle | 0% in one half of the court |
| Ball-following tracker | 100% of all arrivals; it never misses, so there are no fresh serves to count |

- **Tracker rule:** press up if the ball's centre is more than 1 px above the paddle's centre, down if more than 1 px below, otherwise stay.
- **Parked curve,** 3 seeds pooled, % of fresh serves:

| Top edge (px) | 0 | 2 | 5 | 8 | 11 | 14 | 17 | 20 | 23 | 26 | 29 | 32–44 | 47 | 50 | 53 | 56 | 59 | 62 | 65 | 68 | 71 | 74 | 76 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| % | 17.2 | 19.6 | 21.6 | 21.0 | 23.3 | 22.2 | 19.6 | 18.4 | 12.7 | 5.4 | 1.8 | 0.0 | 1.7 | 5.3 | 13.3 | 18.9 | 20.6 | 21.7 | 22.7 | 20.5 | 20.2 | 20.0 | 17.5 |

- **Fresh serves per parked height,** per seed with the 4 copies pooled: about 2,000–2,300 near the walls (top edges 0–20 and 56–76), rising through the middle to about 3,270–3,290 for tops 32–44. Those bounce nothing, so every serve after the first is a fresh serve. Pooled over the 3 seeds that is 6,000–9,900 per height. This is a sanity check, not a pass criterion: a rebuild's counts should come within about ± 5% (the spec writer's guide). Counts well off mean the serve, the pause or the fresh-serve rule differs.
- These players don't read the screen, so the numbers hold for both screens.
- **Setup:** the same environment as training and the frozen test, with the 20-frame junk pause on. The die runs as one environment of 4 games and the parked paddles as one of 108 games (6.2).
- **Pass tolerances** (set by the spec writer, not by the user):
  - die pooled over 4 dice and 3 seeds: 13.7% ± 1.5 points (the old n was 7,204);
  - every height of the pooled parked curve within ± 2 points of the table above (the old n was 6,000–9,900 per height);
  - mid-court tops 32–44: exactly 0%;
  - tracker: 100%.
- The best height may differ from 11 px: heights 5–14 are within noise of each other. Any of them passes.
- **Only these four tolerances are pass criteria.** The other rows of the first table are for diagnosis: the best parked paddle per seed, the 5–20 / 56–71 band, and 0% in one half. A rebuild that meets the tolerances should match them; if one doesn't, find out why before training.

---

## 7. Runs and pass marks (fixed before running)

### R1 — Bars + junk, outlook on, fixed roles, 500,000 steps

**Reference (old run, same config, frozen at 500k, seeds 995–997):** pooled 57.3% of fresh serves (n 2,702). Per module 53.9 / 65.9 / 65.8 / 48.1% shown and 17–21% hidden. Every module ≥ 39% in each half of the court. In training, 26.4% in the first 100k rising to 62.5% in 400–500k, crossing 50% at about 220k.

**Passes if all of these hold at the 500k checkpoint, frozen:**
1. Pooled ≥ 47.3% (reference − 10 points), and pooled above the best parked paddle with z > 3.
2. Shown − hidden with z > 3 in at least 3 of 4 modules.
3. At least 35% in each half of the court in at least 3 of 4 modules.
4. **Junk aversion:** R in the 20 steps after a miss is more than 1 SD below R in the 20 steps after a hit, in at least 3 of 4 modules, over 400–500k.

### R2 — Pixels + junk, outlook on, fixed roles, 600,000 steps

**Reference (old run, same config, frozen at 500k):** pooled 22.7% (n 6,118); best parked paddle 23.3%; die 13–15.5%. Shown − hidden per module: +10.1 (z 7.0), +4.2 (z 3.0), −2.3, +8.1 (z 6.0), so 2 of 4 clear z > 3.
**Second reference (old run without the outlook term, 593,900 steps):** module 1 shown − hidden +7.2 points (z 4.5), and +5.3 over the best parked paddle (z 4.2). Modules 2–4 showed no use of the ball.

**Passes if, at the 500k checkpoint, frozen:**
1. Shown − hidden with z > 3 in at least 2 of 4 modules.
2. Junk aversion as in R1, over 400–500k.

**Reported, not judged:** pooled play against the parked paddle; play at 600k; where each module waits and which half it covers.

### After R1 and R2: pause

The pause comes with a report: pass/fail per mark, the numbers next to the references, and anything that came out differently from the old runs.

---

## 8. Role assignment by development (only if the plug test passes)

The plug test (request 3 in the requests file) runs the same bars benchmark with roles grown by the development step instead of laid out by hand.
- **If it passes:** this section is filled with the development rule (rows W1–W3) and the rebuild adds it as an option after R1 and R2 pass.
- **If it fails:** the rebuild keeps fixed roles, and the development stays future work.

The publication runs R1 and R2 use fixed roles either way, because that is the configuration with known references.

**Status (2026-12-15):** the plug test has not run, so this section doesn't apply yet. The rebuild builds fixed roles only.

---

## 9. Known-good table

**Status key:**
- **code:** a former EXTRACT row, filled from the code and the reference runs' config snapshots.
- **report ✓:** a value from the reports, checked against the code; they agree.
- **CONFLICT:** v0 or a report said something else; the code's value is given.
- **measured:** measured on the reference machine on 2026-12-15.

Sources in brackets: `p.` = `src/agents/module/`, `cfg` = the run's resolved config snapshot (`runs/<group>/<run>/config.yaml`), identical between the two runs except `bench.pong.screen`.

| Row | Item | Value | Status |
|---|---|---|---|
| **Environment** | | | |
| E1 | Frame | 84 × 84, one channel, float in [0, 1]; court pixels binary; bars graded 0.1–1.0; junk binary [src/benches/pong.py, SIDE; render] | code |
| E2 | Paddle | left edge, columns 0–1, 8 px tall (cfg bench.pong.paddle_h 8), 3 px per step, top edge clamped to [0, 76], starts at 38 [pong.py PAD_W, PAD_SPEED, reset] | report ✓ / code |
| E3 | Buttons | 0 = up (−3 px), 1 = down (+3 px), 2 = stay [pong.py step: move table] | **CONFLICT** (v0: up / stay / down) |
| E4 | Serve | from (41, 41) towards the paddle; \|θ\| uniform in [20°, 60°], sign random (cfg min_angle_deg 20, max_angle_deg 60) [pong.py _serve]. The "uniform in ±60°" in GAPS.md is the classic game's default, before active Pong. | code (resolves v0's conflict) |
| E5 | Ball | 2 × 2 px, speed 2 px/step, court 84 × 84; walls clamp, right wall resets x to 82 [pong.py BALL, SPEED, step] | code |
| E6 | Hit rule | rows overlap ⇔ centres < 5 px apart, checked on every step with x_b < 2 and v_x < 0, including the step x_b goes below 0 [pong.py step] | report ✓, refined |
| E7 | Outgoing angle | 20° + 40° · \|off\|, off = (ball centre − paddle centre)/5 clipped to ±1, direction sign(off), speed 2, x set to 2 (cfg english true) [pong.py step] | report ✓ / code |
| E8 | Junk | 20 frames (cfg miss_noise_frames 20); each pixel 1 with p 0.5, new every frame; its own generator (serve seed + 1), drawn every step; the game frozen for 20 steps, buttons ignored [pong.py] | report ✓ / code |
| E9 | Bars | 8 bars of 10 rows from row 2, full width; brightness 0.1 + 0.9 · clip(1 − x_b/82, 0, 1); paddle not drawn (cfg screen dishbrain) [pong.py DISH_*, _dish] | report ✓ |
| E10 | Bars: bar index | d = ball centre − paddle centre; edges −25, −12.5, −5, 0, 5, 12.5, 25 px (multiples of the contact half-width 5); bar = number of edges ≤ d [pong.py dish_edges, dish_bar] | code |
| E11 | Config files | `configs/benches/b2_pong_dish_value.yaml` → `b2_pong_dish.yaml` → `b2_pong_noise.yaml` → `b2_pong_active.yaml` → (`b2_pong.yaml` → `module_m0.yaml` → `control_fix4.yaml` → `base.yaml`) + `amend_pilot.yaml`. The pixel run is the same without `b2_pong_dish.yaml`. The plan adds the drive settings (D2) and logging options | report ✓ |
| E12 | Fresh serve | an arrival whose previous arrival was a miss; the first serve is excluded; halves split at a contact centre of 42 [src/tools/pong_long2_test.py halves; pong_long.py serves] | code (new row) |
| **Module** | | | |
| M1 | Step order, first step | section 4.13 [p.agent act_batch, learn_batch; src/run/bench.py _loop] | code |
| M2 | Cell counts | P 169 + 36 + 9 = 214; F 16 groups × 5 = 80; V 16; A 32; total 342 (cfg module.f_groups 16, f.group_size 5, module.v_cells 16, module.a_cells 32) [p.wiring GRID; run log] | **CONFLICT** on F (v0: "16 groups, each a pair of twins") |
| M3 | Sizes | every cell 100 hidden units (cfg module.hidden, p.hidden, f.hidden = 100); 16 axon outputs each (AXON); inverse and outlook heads 256 hidden (cfg p.head_hidden) | report ✓ / code |
| M4 | Learning rates | P cells and all P heads 10⁻⁴ × m_s (cfg p.lr); F 10⁻⁴ (cfg f.lr); F gates 10⁻⁵; V and A 2.5 × 10⁻⁴ (cfg va.lr); V and A gates 2.5 × 10⁻⁵ (cfg gates.lr_mult 0.1) | code |
| M5 | String | L = 22,891; regions and order in 4.2 [p.comstring module_layout; wiring.json layout] | code |
| M6 | Wiring | 4.3. F: 64 drivers + 3 efference. V: 128 from {efference, drivers, F com, A com}. A: 128 from {efference, drivers, F com, V com, A com}. Bleed 0.02 (cfg module.bleed); fan-in 128 (cfg module.fan_in); then 8 chemicals. Genome seed 300; one genome per module, drawn as a batch [p.wiring build_wiring] | report ✓ / code |
| M7 | Gates | g = 0.05 + 0.95 σ(γ), γ₀ = +2; cost 0.001 · mean_j σ(γ_j) per gate vector, added to the owner's loss (cfg gates.cost 1e-3); lr 0.1 × owner (cfg gates.lr_mult) [p.cells gate_values, gate_cost] | report ✓ / code |
| M8 | PPO | rollout 128 (cfg training.rollout_steps); 4 epochs (ppo_epochs); minibatch 32 (ppo_minibatch); clip 0.2 (ppo_clip); entropy 0.01 (entropy_coef); value 0.5 (value_coef); γ 0.99; λ 0.95; advantages normalised per minibatch per module, unbiased std + 10⁻⁸; per-cell clip 0.5 (va.max_cell_norm), gates unclipped; value loss summed over V cells, unclipped [p.ppo] | report ✓ / code |
| M9 | Chemicals | order R, NORM, NE (bore), TEMP, DA, ACh, χ², STRAIN; definitions in 4.8 [p.comstring CHEMICALS; p.core chemicals] | code |
| M10 | Decoder | z = mean of the 32 actors' logits; π = softmax(z / TEMP); TEMP from the core, 1.0–1.5 [p.decoder] | report ✓ |
| M11 | P sheets | per-cell MLP: in → 100 ReLU → 16 (in = 144, 144, 64); sheet-wide inverse head (2 · n_s · 16) → 256 ReLU → 3 (5,408 / 1,152 / 288 inputs) [p.cells FeedforwardSheet; p.p_sheets] | report ✓ / code |
| M12 | P losses | weights 1 / 1 / 1 (+ outlook 1) (cfg p.loss_weights); each term ÷ max(its EMA, 10⁻⁴) (EMA 0.999, set by the first value, itself unfloored); VICReg std √(var + 10⁻⁴), hinge 1; covariance ÷ 16 · 15; 64 pairs = 128 frames (cfg p.vicreg_pairs 64), every step (cfg p.vicreg_every 1) [p.p_sheets learn] | report ✓ / code |
| M13 | P frame buffer | 4,096 transitions (cfg p.fifo), 4,097 frames, 8-bit | report ✓ |
| M14 | F | target: the group's 64 gain-controlled next drivers, detached; MSE for t < 5,000 (cfg f.variance_warmup_steps), NLL after; log σ² clamped to [−6, 2]; σ = exp(0.5 log σ²); bootstrap p 0.8 (cfg f.bootstrap_p) [p.f_groups] | report ✓ |
| M15 | Homeostasis | rate 0.001, EMA 0.999, a in [0.1, 10], c ← c − 0.001 m, on F, V and A (cfg core.homeostasis true) [p.homeostasis] | code (new row) |
| M16 | Inhibition | χ² EMA 0.99, target 0.05 (cfg core.chi_target), rate 0.001 (cfg core.inhibition_rate); I stays 0 in both runs (χ² ≈ 0.0005) [p.core regime; run logs] | code (new row) |
| M17 | Shadow | τ = 0.9998 (cfg p.shadow_tau), on (cfg p.shadow true) | report ✓ (new row) |
| **Drive** | | | |
| D1 | Drive formula | R = (1 − λ_eff) C + λ_eff P; C = norm − 0.3 bore (cfg training.boredom_coef 0.3); P = −z_slow(F error) [p.core step, drive balance] | report ✓ |
| D2 | λ, κ | λ 0.5, κ 0.3; pred_signal error (cfg core.balance.*, set by the plans) | code |
| D3 | Normaliser | EMA α 0.99 (cfg training.reward_norm_alpha), starts m 0 v 1, eps 10⁻⁸, z uses the updated mean, clip ±5 (cfg training.reward_clip) [p.core _normalise] | code |
| D4 | bore | EMAs 0.99 / 0.998 (cfg boredom.lp_alpha_fast, lp_alpha_slow) of raw ERV, start at 0; bore = σ(−5 (f − s)/(s + 10⁻⁸)) (lp_sensitivity 5) from t ≥ 5,500 (lp_warmup_steps), else 0. TEMP: heat ×1.005 when bore > 0.5, cool ×0.998, range [1, 1.5], from t ≥ 150 (boredom.warmup_steps) | code |
| D5 | Slow P window | first value sets the mean (variance 0); α_n = min(0.9999, n/(n + 1)): an exact running mean for about 10,000 steps, then EMA 0.9999 (cfg core.balance.p_norm_alpha 0.9999) | code |
| D6 | strain | s = σ(z_fast(F error)); rise rate 1/20 when s > strain, decay rate 1/500 otherwise; starts at 0. Measured 0.71–0.78 in both runs (logs), so λ_eff ≈ 0.53–0.62 after t = 5,500 and ≈ 0.72 before | report ✓ / code |
| **Outlook term** | | | |
| O1 | Head, weight, replay | head (2 · n_s · 16) → 256 ReLU → 1; MSE ÷ its EMA (0.999, floor 10⁻⁴), weight 1 (cfg p.value.weight); 32 targets per step (pairs), with replacement, from a 4,096-target ring (replay), usable while both frames are in the frame buffer; targets standardised per module with rate 1 − 0.999¹²⁸ per rollout (target_ema 0.999), std floor 10⁻³, clip ±5; lr 10⁻⁴ × m_s; own generators [p.p_sheets init_value, add_value_targets, _value_batch, learn] | code |
| O2 | Target | V's GAE return target, γ 0.99, λ 0.95, handed over at each PPO update, tied to frame x_t; head input (x_{t−1}, x_t) | report ✓ |
| **Amendments** | | | |
| A1 | F gain control | lagging mean and spread with time constants 5,000 (cfg f.norm.tau_mean, tau_spread), bias-corrected; spread floored at 0.1 × the median spread (floor_rel), absolute floor 10⁻⁴; z clipped to ±5 (clip); applied to F's input and target [p.f_groups adapt, normalise] | code |
| A2 | Critical period | jump > 0.2 → m × 1.01 (cap 1); otherwise, if mature (slow CE < 0.9 · ln 3 (cfg p.cp_mature_frac) or t ≥ 50,000 (cp_force_after)), not improving ((s − f)/s < 0.01) and parent m ≤ 0.5 → m × 0.9995 (floor 0.05); EMAs 0.01 / 0.002 [p.p_sheets _critical_period] | code |
| **GPU** | | | |
| G1 | Versions | Python 3.12.8, PyTorch 2.11.0+cu128, CUDA 12.8, cuDNN 9.19.0 (91900), driver 572.61, Windows 11 build 26300 [run manifests; measured] | measured |
| G2 | Precision | float32 everywhere; core state float64; frame buffer uint8; TF32 off for matmul and cuDNN; no mixed precision [src/run/factory.py setup_torch] | code |
| G3 | Determinism | deterministic algorithms off; cuDNN benchmark default; named generators only; no bitwise GPU guarantee [factory.py; src/common/seeding.py] | code |
| G4 | Batching | 1 process, I = 4 modules; one flat parameter tensor per role; one batched matmul per role (module × cell); gather reads [p.cells; p.comstring] | code |
| G5 | Batched Adam | fused Adam kernel over per-cell (F) or per-module views, each with its own step counter; per-module lr scale by one call per module | **CONFLICT** (v0: "bias correction as Python floats per step count"; that is the unused reference path) |
| G6 | Compile and graphs | none | code |
| G7 | Memory | 0.95 GB after build; peak 1.32 GB allocated / 1.49 GB reserved per 4-module run; 2 runs fit on 4 GB, 3 don't | measured |
| G8 | Speed | bars, term off 15.2; bars, term on 11.6; pixels, term on 11.1–12.0; sharing the card about 6.3; frozen tests about 18 (steps/s, 4 modules) | measured / logs |
| G9 | Machine | Windows file lock on the progress file (retry 5×, then skip); atomic checkpoint writes; detached runs with a stop file; heavy outputs on D: [src/run/bench.py _progress; src/common/checkpoint.py] | code |
| **Harness** | | | |
| H1 | Resume | fresh game, serve generator reseeded to its seed + t₀, junk generator + 1; the module keeps its last frame; rows past t₀ set aside [bench.py run_bench] | **CONFLICT** (v0: "must replay the same serve stream") |
| H2 | Frozen test | learning off in P, F, V, A and gates; homeostasis, gain control, core, hidden states keep running; ACh frozen [src/tools/pong_long2_test.py play_checkpoint] | code (new row) |
| H3 | Junk aversion | 6.3 [src/instruments/hitmiss.py] | code (new row) |
| H4 | Logging cadence used by the references | trace in 20,000-step chunks, hit-against-miss every 5,000, probe samples every 25, game counts every 1,000, checkpoints every 100,000 (plan `set` options) | code (new row) |
| **Development (plug test only)** | | | |
| W1 | Development rule and seeds | variant: recruit only line-free progenitors (GAPS.md finding 6: 16–17 F groups, V 15–16, A 24–27, 9–10 orphaned lines on seeds 0–2). Not run in this session | pending (request 3) |
| W2 | Resulting counts per type, orphaned lines | — | pending (request 3) |
| W3 | How a grown module is wired into the runtime | — | pending (request 3) |

---

## 10. Compute budget (GTX 1650, 4 GB)

| Job | Steps | Time alone on the card | Time sharing the card |
|---|---|---|---|
| Environment calibration | — | minutes | — |
| R1 bars | 500k | about 12 h at 11.6 steps/s, plus about 1 h of frozen test | about 22 h at 6.3 steps/s |
| R2 pixels | 600k | about 15 h at about 11.3 steps/s, plus 1–2 h of frozen test | about 26 h |

- R1 and R2 fit on the card together. In the old runs, sharing the card with another training run cut each run to about 6.3 steps/s (just over half its speed alone). Both together therefore take about 26 h, against about 27 h one after the other.
- Measure steps/s in the first 10 minutes of the shared run and decide then. Running them one after the other gives clean timing at almost no cost.
- Disk: a checkpoint is about 0.94 GB. At one per 50k that is 10 for R1 and 12 for R2, about 21 GB, plus traces.

---

## 10a. Non-obvious details

These are the things a careful rebuild would get wrong, simplify away or "fix". Each gives what it is, why it matters, what goes wrong without it, and the evidence. "Inferred" means no direct evidence.

### Timing

**N1 — Copy-on-swap double buffer, three swaps per step, none in the learning half.**
- **What:** writes go to the write buffer. A swap exchanges the two buffers and then copies the read buffer into the write buffer. Swaps happen at the start of act, after the P pass and after the V/A tick.
- **Why it matters:** it fixes who sees what and when.
  - V and A see the drivers of the current frame with no lag.
  - They see F com, the chemicals and the efference one step late, and V com and A com from their own previous tick.
  - The decoder reads the logits just written.
- **Without it:** a single buffer, or zeroing on swap, changes the lag structure. Unwritten slots would read 0 or stale values.
- **Evidence:** tests `test_step_cycle_timing` and `test_viii_swap_keeps_unwritten_slots`; EXPERIMENT §3.

**N2 — PPO runs at the start of act(t+1), after the P pass and before the V/A tick.**
- **What:** the update for rollout steps t−127 … t runs inside act(t+1). The bootstrap comes from a V-only tick on the drivers of x_{t+1}. The tick that chooses a_{t+1} then uses the updated weights.
- **Why it matters:** the bootstrap sees the next frame. At a rollout boundary the buffer is full, not empty, so the checkpoint stores it. The first update is at act(129).
- **Without it:** running PPO at the end of learn(t) would need the next frame's drivers before P has run.
- **Evidence:** GAPS.md finding 5; `agent.act_batch`.

**N3 — The bootstrap tick doesn't advance V's hidden state and writes nothing.**
- **What:** the bootstrap tick uses the pre-update weights and V's current hidden state. Its result is used only for GAE.
- **Why it matters:** the real tick of the same step must start from the same hidden state.
- **Without it:** V would tick twice in one step.
- **Evidence:** `agent._v_value` and `act_batch`.

**N4 — F's target D_{t+1} comes from the shadow weights before this step's shadow update.**
- **What:** D_{t+1} is made by the same weight version that produced D_t.
- **Why it matters:** F predicts the world's change through a fixed encoder, not the encoder's own update.
- **Without it:** F's error, and so R, would carry the per-step encoder drift (inferred).
- **Evidence:** EXPERIMENT §3, weight-version table; `p_sheets.learn` docstring.

**N5 — F's forward pass sees only its gain-controlled input at t, the button and its hidden state.**
- **What:** the gain-control statistics are updated with D_t before use, and the same statistics normalise the target. Nothing from t+1 enters the forward pass.
- **Why it matters:** this is the leak rule. F must not see the frame it predicts.
- **Without it:** F could predict perfectly, curiosity would die, and P would be trivially high.
- **Evidence:** `test_i_f_forward_ignores_next_frame`; `f_groups.adapt` comment.

**N6 — R_t is the reinforcement for a_t.**
- **What:** R_t is computed in learn(t) from F's error on x_{t+1}, and stored with step t. DA is δ_{t−1}, one step late.
- **Why it matters:** this is the credit alignment for PPO.
- **Without it:** an off-by-one shifts credit to the wrong button (inferred).
- **Evidence:** `agent.learn_batch`, `core.step`.

**N7 — The temperature the decoder uses at step t+1 was updated at step t.**
- **What:** the TEMP chemical carries the temperature for the next act. PPO recomputes log-probabilities at the stored temperature of each step.
- **Why it matters:** PPO's ratio must compare the same distribution.
- **Without it:** systematic ratio errors whenever the temperature moves (inferred).
- **Evidence:** `core.step` (temp_used versus temp), `ppo_update`.

**N8 — Warm-ups.**
- **What:**
  - TEMP is fixed at 1 for t < 150.
  - bore is 0 for t < 5,500, so λ_eff ≈ 0.72 early.
  - F uses MSE for t < 5,000.
  - VICReg starts once the frame buffer holds 64 transitions.
  - PPO first runs at act(129).
  - The outlook term starts at learn(129).
  - The slow P is an exact running mean for its first 10,000 steps.
  - No sheet can close its critical period before it is mature, or before step 50,000.
- **Why it matters:** these shape the first 50k steps.
- **Without it:** a different early course. For the MSE warm-up the failure is known: N48.
- **Evidence:** code; the logs show λ_eff 0.72 at t = 500–5,000, then 0.53–0.62.

**N9 — First step.**
- **What:** the module's reset writes x_1 to the retina slots of the write buffer, published by the first swap, and pushes it into the frame buffer.
  - The rest of the string is 0 and the hidden states are 0.
  - DA is 0 at the first learn, and the slow P's z is 0.
  - The outlook target of step 1 is never used.
- **Why it matters:** this defines the start state.
- **Without it:** small, but bitwise-irrelevant differences only (inferred).
- **Evidence:** `agent.reset_batch`, `core.step`, `p_sheets._value_batch`.

**N10 — Resume is a fresh game, not a replay.**
- **What:** described in 6.1.
- **Why it matters:** the bars reference itself was resumed twice from its 400k checkpoint, after a Windows file lock at 420k and a reboot at 444.6k. Its last 100k steps are such a continuation.
- **Without it:** nothing breaks, but a rebuild that tries to replay the serve stream exactly can't, because serves depend on when misses happen.
- **Evidence:** `bench.run_bench`; the bars run's log; `tests/test_bench_resume.py`.

**N11 — The junk pause freezes the game but not the module.**
- **What:** for 20 steps the environment ignores the buttons, but the module keeps acting and learning.
  - Its efference copy records the button it pressed, although nothing moved.
  - P's inverse head trains on junk transitions, where the button can't be read off, so its loss jumps and ACh rises.
  - F trains on them too, and that is where its σ on the junk grows.
  - The paddle waits exactly where it missed.
- **Why it matters:** this is the aversion mechanism (4.8), and it explains why "where the paddle waits" equals "where it missed".
- **Without it:** muting the module or skipping learning during the junk would remove the signal the whole DishBrain result rests on (inferred).
- **Evidence:** `pong.step`; `test_miss_noise_pauses_the_game_and_shows_noise`; PONG_LONG.

**N12 — The efference copy is the executed button.**
- **What:** the efference is what was pressed, even when the game is paused.
- **Why it matters:** the inverse head's target and F's input are what the module did, not what moved.
- **Without it:** if you write "no-op" during the pause, P's ACh behaviour changes (inferred).
- **Evidence:** `agent.learn_batch`; `bench._loop` passes the module's own action.

**N13 — Contact is checked on several steps (the exact hit rule).**
- **What:** the overlap test runs on every step with x_b < 2 moving left, including the miss step.
- **Why it matters:** it sets the die, parked-paddle and module hit rates.
- **Without it:** a single check where the ball crosses x = 2 gives different rates and fails the calibration table.
- **Evidence:** `pong.step`. The harness's contact rule reproduces every recorded hit and miss (`pong_spot`).

**N14 — The serve and junk generators draw on every step.**
- **What:** fixed random-number use, whatever happens in the game.
- **Why it matters:** A/B arms of a test face the same generator states whatever the paddle does, and the serve stream is the same with or without the junk.
- **Without it:** arms aren't comparable on the same seed.
- **Evidence:** `test_pong_same_seed_same_serves_whatever_the_actions`.

### Gradient boundaries

**N15 — P never receives a gradient from F, V or A.**
- **What:** drivers are computed without gradient, F's targets are detached, and PPO treats its inputs as data.
- **Why it matters:** the old prototype's encoder collapsed when the predictor's gradient reached it. It mapped everything to one point, which gave zero error and zero curiosity.
- **Without it:** collapse.
- **Evidence:** `test_ii_no_gradient_into_p_from_f_v_a`; the old prototype's architecture notes ("Do NOT route predictor gradients through the encoder").

**N16 — Each sheet's gradient stays in that sheet.**
- **What:** P2 and P3 read the lower sheet's shadow outputs, which carry no gradient.
- **Why it matters:** learning stays local, and each sheet has its own critical period.
- **Without it:** P3's loss would train P1 with a different objective balance (inferred).
- **Evidence:** EXPERIMENT §4.1; `p_sheets` docstring.

**N17 — The outlook term predicts V's target; it never maximises V's output.**
- **What:** the gradient stays inside the sheet and its own head.
- **Why it matters:** if P could raise V's output, it would learn to fool V (wireheading).
- **Without it:** inferred. This was argued and never run.
- **Evidence:** `plans/pong_value.yaml`; `test_value_term_trains_p_only_and_its_outlook_is_logged`.

**N18 — Gradient reach in F, V and A.**
- **What:** an F cell's loss reaches only that cell and its group's gate vector. A V cell's value loss reaches only that cell. The policy loss reaches every actor through the mean vote, and never V.
- **Why it matters:** locality, and the ensemble stays an ensemble.
- **Without it:** shared gradients make the 5 members of a group converge, so disagreement (curiosity) dies (see N49).
- **Evidence:** `test_iii_gradient_paths`.

**N19 — PPO recomputes one step from the stored, ungated inputs and the stored hidden states.**
- **What:** there is no backpropagation through time. Gates are applied at recompute, so they get the gradient.
- **Why it matters:** this is cheap and local, and it is what produced the references.
- **Without it:** BPTT would be a different learner.
- **Evidence:** `ppo.py`; GAPS GAP-6.

**N20 — The axon readout R_ax is fixed.**
- **What:** a and c are set only by homeostasis.
- **Why it matters:** training R_ax would need gradients across the string, from the cells that read it.
- **Without it:** non-local learning.
- **Evidence:** EXPERIMENT §2.2.

### Small numbers

**N21 — Gate floor 0.05 and γ₀ = +2 (g ≈ 0.89).**
- **Why it matters:** a gate never closes fully. Early on everything looks like noise, because the neighbouring cells haven't learned anything yet.
- **Without it:** gates closing on still-untrained inputs (inferred).
- **Evidence:** EXPERIMENT §4.5.

**N22 — log σ² is clamped to [−6, 2], with a 5,000-step MSE warm-up.**
- **Why it matters:** NLL from step 0 drives σ towards zero, because the predictor claims infinite certainty.
- **Without it:** σ collapse, and ERV explodes or dies.
- **Evidence:** the old prototype's notes, "Do NOT use NLL loss from step 0".

**N23 — ERV divides a variance (units²) by a mean σ (units) + 10⁻⁸.**
- **What:** the units are mixed. Keep them; don't "fix" it into a ratio of like units.
- **Why it matters:** it sets the scale and the dynamics of curiosity.
- **Without it:** a different curiosity signal (inferred).
- **Evidence:** GAPS GAP-2 and GAP-3; `core.erv`.

**N24 — TF32 off.**
- **Why it matters:** ERV lives near 10⁻³, and TF32's 10-bit mantissa would swamp its differences.
- **Without it:** noisy curiosity (inferred from the design note).
- **Evidence:** the `setup_torch` comment.

**N25 — Boredom is relative and is fed raw ERV, not the normalised one.**
- **What:** (f − s)/(s + 10⁻⁸), times −5, through a sigmoid.
- **Why it matters:** with an absolute difference, bore stayed at 0.5 for a whole run, because ERV is tiny. The normaliser also removes exactly the trend that boredom measures.
- **Without it:** dead boredom and a constant temperature.
- **Evidence:** the old prototype's failure modes FM-9 and "Do NOT feed normalized reward to the LP boredom detector".

**N26 — VICReg √(var + 10⁻⁴); term divisors floored at 10⁻⁴; term means set by their first value.**
- **What:** the floor is applied to the divisor when it is used, never to the stored EMA (4.5).
- **Why it matters:** every term enters at weight 1 relative to its own scale, so no term wins by units.
- **Without it:** division blow-ups early, or one term dominating (inferred).
- **Evidence:** GAPS, "Implementation choices".

**N27 — The normaliser's z uses the updated mean.**
- **What:** it starts at m 0, v 1, with eps 10⁻⁸ and clip ±5. The slow P instead starts at the first error, with variance 0.
- **Why it matters:** these give the early values of C, P and strain.
- **Without it:** a different start (small effect, inferred).
- **Evidence:** GAPS GAP-7; `test_balance_slow_p_keeps_a_lasting_drop_positive`.

**N28 — F gain control: spread floor 0.1 × the median spread, absolute floor 10⁻⁴, clip ±5.**
- **Why it matters:** gain is capped at 10×, so the junk returning after quiet, or a dead driver, gives a bounded "glare", not a blow-up.
- **Without it:** huge z on near-constant drivers (many drivers are constant on the bars screen: inferred).
- **Evidence:** the `amend_pilot.yaml` comments; `f_groups`.

**N29 — Outlook target: std floor 10⁻³, clip ±5, per-rollout rate 1 − 0.999¹²⁸.**
- **Why it matters:** these give stable target scales for the head.
- **Without it:** unknown (inferred).
- **Evidence:** `p_sheets.add_value_targets`.

**N30 — Homeostasis gain range [0.1, 10], rate 10⁻³.**
- **Why it matters:** outputs stay near zero mean and unit variance, with neither silence nor explosion.
- **Without it:** this is arm X5 of the original design, which was expected to oscillate.
- **Evidence:** EXPERIMENT §4.6.

**N31 — Replayed frames are 8-bit.**
- **What:** VICReg and outlook frames are quantised; the current transition's frames aren't.
- **Why it matters:** this is memory (29 MB for the buffer). The bars' brightness is quantised to steps of 1/255.
- **Without it:** nothing breaks, but memory grows four-fold.
- **Evidence:** `p_sheets.FrameFIFO`.

**N32 — Separate generators per part.**
- **What:** the outlook head has its own initialisation and replay generators.
- **Why it matters:** turning the term on changes nothing else. That is how the term's effect was isolated: with it off, the module reproduced the bars run's log exactly.
- **Without it:** A/B comparisons confounded by different initialisations.
- **Evidence:** `test_value_term_leaves_every_other_weight_and_draw_unchanged`; the plans.

**N33 — Adam step counters.**
- **What:**
  - Each F cell and each F gate vector has its own counter; masked-out cells don't advance it.
  - Every other optimiser has one counter.
  - The outlook head's counter starts at its first step.
  - P's critical period scales the learning rate per module.
- **Why it matters:** this is per-cell independence, the batched equivalent of independent optimisers.
- **Without it:** bias correction wrong for masked cells (inferred, small).
- **Evidence:** `adam.py`; `test_v_batched_adam_equals_torch_adam`.

**N34 — P cells of a sheet start identical within a module, and each sheet has one inverse head.**
- **What:** the template is like weight sharing at birth. The inverse head reads the whole sheet.
- **Why it matters:** this is the starting representation, and the inverse loss is a sheet-level signal.
- **Without it:** a per-cell inverse head is a different objective (inferred).
- **Evidence:** EXPERIMENT §2.2; `cells.FeedforwardSheet`; `p_sheets`.

**N35 — Per-cell gradient clip of 0.5 on V and A, gates excluded.**
- **Why it matters:** no update couples cells, because a global clip would let one cell's gradient scale another's.
- **Without it:** coupled updates.
- **Evidence:** GAPS, "Implementation choices".

### Looks like a bug, must stay

**N36 — strain is pinned near 0.75, so the balance never moves.**
- **What:** λ_eff ≈ 0.72 before t = 5,500 and 0.53–0.62 after.
- **Why it matters:** the references were made with an effectively constant mix.
- **Without it:** a "fixed" strain rule would make λ move, and that is a different drive.
- **Evidence:** PONG_FINDINGS F7; both reference logs (strain 0.71–0.78).

**N37 — Inhibition never switches on.**
- **What:** χ² ≈ 0.0005, far below the 0.05 target, so I stays 0 for the whole run.
- **Why it matters:** the loop is wired but inactive. Don't lower the target or rescale χ².
- **Without it:** retuning it would subtract region means from V's and A's inputs, a change of behaviour.
- **Evidence:** both run logs (inh = 0.000 throughout).

**N38 — Gates barely move.**
- **What:** at 0.1× the owner's learning rate, γ shifts by about 1 unit per 100k steps.
- **Why it matters:** the references ran with effectively fixed gates near 0.89.
- **Without it:** faster gates would let cells mute inputs (in the old limbic experiment they muted R and NORM).
- **Evidence:** GAPS.md finding 2; PONG_FINDINGS problem 7.

**N39 — The critical period throttles the outlook head too.**
- **What:** on bars, P1's m closed to about 0.05–0.2 within the first 10–60k steps. On pixels, P1's m was 0.2–0.5 early and back near 0.96 from about 300k. Inferred: the junk transitions keep making the inverse loss jump.
- **Why it matters:** the outlook term learns at 10⁻⁴ × m.
- **Without it:** a separate learning rate for the head is a different system.
- **Evidence:** PONG_DISH_VALUE report, internals table; the pixel run's log.

**N40 — "Twin groups" are groups of 5.**
- **What:** the 5 members share wiring and gates and differ only by their initialisation and their masks.
- **Why it matters:** curiosity is their disagreement.
- **Without it:** pairs (v0's reading) would give an ERV over 2 heads, a different signal.
- **Evidence:** `f_groups` docstring; the run log ("80 F (16 twin groups)").

**N41 — The readouts, limbic nucleus and probes are observability or opt-in.**
- **What:** readouts were on in both runs, but change nothing (tested). Limbic was off.
- **Why it matters:** the rebuild can omit all three.
- **Without it:** nothing.
- **Evidence:** `test_readouts_change_nothing_and_stay_in_range`; cfg (no limbic key).

**N42 — DA is computed but nothing learns from it.**
- **What:** it is one of the 8 inputs to V and A.
- **Why it matters:** keep it as an input. Don't wire it into a learner.
- **Without it:** a three-factor learner is a different arm (X6).
- **Evidence:** `core.step`; the PPO learner (cfg va.learner ppo).

**N43 — F's error is measured in gain-controlled units.**
- **What:** absolute F error, and the R scales derived from it, differ by screen.
- **Why it matters:** compare within a run, or as ratios. Don't compare the absolute R between bars and pixels.
- **Without it:** misleading cross-screen comparisons.
- **Evidence:** PONG_GRATING caution.

**N44 — Bleed lets V and A read raw pixels and output lines, and most actors never read the button.**
- **What:** about 1–2 retina pixels per V or A cell. Only 1–2 of the 32 actors read an efference slot.
- **Why it matters:** this is part of what the actors see. "Direct access to raw vision" mattered in the old runs (requests file).
- **Without it:** removing bleed changes the actors' inputs (inferred).
- **Evidence:** the wiring pools (4.3); the input probe of 2026-12-06.

**N45 — A module's genome depends on the module count.**
- **What:** all 4 genomes are drawn as one batch from one generator.
- **Why it matters:** "module k" is the same genome across runs only when 4 are built. The references pair modules by genome.
- **Without it:** irrelevant to the statistics, but the per-module pairing with the references is lost.
- **Evidence:** `wiring.build_wiring`; GAPS.md finding 3.

**N46 — The VICReg batch is 128 frames.**
- **What:** variance and covariance are taken over all 128 frames of the 64 pairs. The pairing doesn't matter for these terms.
- **Why it matters:** it sets the batch statistics.
- **Without it:** a 64-frame batch is noisier (inferred).
- **Evidence:** `p_sheets.learn`.

### Tried and failed (don't bring back)

**N47 — An encoder trained by the predictor's gradient.**
- **What:** the old prototype collapsed this way (N15).
- **Evidence:** the old prototype's architecture notes.

**N48 — NLL from step 0.**
- **What:** σ collapses (N22).
- **Evidence:** same.

**N49 — Ensemble heads with plain MSE.**
- **What:** the heads converge, so disagreement goes to 0 (old failure FM-8: dis = 0 for a whole run). The fix kept here is heteroscedastic NLL plus bootstrap masks plus independent initialisation.
- **Evidence:** the old prototype's notes, fix 2 versus fix 3.

**N50 — Boredom from an absolute difference.**
- **What:** stuck at 0.5 (N25).
- **Evidence:** old FM-9.

**N51 — Classic Pong, where a hit only flips v_x.**
- **What:** a paddle parked in a corner kept endless rallies (67% bounced, rallies of 170+), and a predictability drive farmed it. Active Pong (hit position sets the angle, nothing shallower than 20°, 8 px paddle) removed that.
- **Evidence:** GAPS.md finding 7; `test_active_pong_has_no_parking_loop`.

**N52 — A predictability-led drive (λ 0.9) and "agency" as the predictability signal.**
- **What:** predictability-led drives found dark rooms: the paddle pressed into the top wall, where "up" changes nothing. Agency kept the paddle moving without aim. The even balance with F's error is what ran.
- **Evidence:** PONG_FINDINGS F1, F2; plans `pong_balance_v2_a`, `v5_a`.

**N53 — A fast predictability window (about 100 steps).**
- **What:** any steady behaviour averaged to 0, and a miss's error spike was paid back within about 100 steps. The slow window (about 10,000 steps) is what ran.
- **Evidence:** PONG_FINDINGS F4; `test_balance_slow_p_keeps_a_lasting_drop_positive`.

**N54 — More training time on pixels.**
- **What:** 1.2 M steps didn't fix pixel play. One module learned a corner camp, waiting at the top wall. The pixel result is expected to stay near parked-paddle level, and R2's mark asks only for use of the ball.
- **Evidence:** PONG_LONG, PONG_LONG2.

**N55 — Bigger receptive fields as a "fix".**
- **What:** P's largest field is 36 of 84 px, so no sensory cell can compute "ball minus paddle". The bars hand that relation over, and that is the finding. Don't enlarge the fields in the rebuild; that is a different experiment.
- **Evidence:** READING_vision; PONG_DISH.

### Harness traps

**N56 — Judge on fresh serves with the exact contact rule.**
- **What:** an older analysis fitted a "reach" to approximate contact. It overstated a parked paddle by about 5 points.
- **Evidence:** PONG_LONG2 notes; `pong_spot`.

**N57 — "Learning off" in the frozen test isn't a full freeze.**
- **What:** described in 6.2. Homeostasis, gain control, the core's statistics and temperature keep running, and ACh is frozen.
- **Why it matters:** the references were measured this way.
- **Without it:** a hard freeze of everything gives different numbers (inferred, size unknown).
- **Evidence:** `pong_long2_test.play_checkpoint`.

**N58 — In-training numbers decide nothing.**
- **What:** live bounce rates are with learning on. Only the frozen test judges.
- **Evidence:** the plans' caveats.

**N59 — The tracker never misses, so it has no fresh serves.**
- **What:** report its rate over all arrivals.
- **Evidence:** the calibration code.

---

## 10b. Change log (v0 → v1)

**(R)** marks a change that alters result-relevant behaviour compared with what v0 described.

1. Added the header's identity block (fingerprint, config hashes, no commit hash) and section 0 (the system on one page).
2. **(R)** Buttons are up / down / stay (indices 0, 1, 2). v0 had up / stay / down. Code wins.
3. **(R)** Serve angle: |θ| uniform on [20°, 60°]. This resolves v0's E4 conflict; GAPS' "±60°" is the classic game.
4. **(R)** Hit rule made exact: an overlap check on every step in the paddle column, including the miss step. v0 had "at contact".
5. **(R)** Outgoing angle formula, and the ball's position after a hit, written out.
6. **(R)** The pause written out: the game freezes for 20 steps, buttons are ignored, the miss frame is already junk, and the first court frame after the junk shows the new serve with the paddle where it missed.
7. **(R)** Junk is binary 0/1. The bars' exact geometry (rows 2–81, 10 rows per bar) and the bar edges are now given.
8. Walls clamp the ball; the right wall resets x to 82.
9. **(R)** F groups are 5 cells sharing wiring and gates, 80 F cells in all. v0 had "a pair of twins". P is 214 cells (169 + 36 + 9). Every part's inputs and sizes are now given.
10. **(R)** P sheets: per-cell MLP with 100 hidden units; the inverse head is sheet-wide with 256 hidden units.
11. **(R)** String: L = 22,891 for 3 buttons; copy-on-swap; three swaps per step. v0 only said "separate buffers".
12. **(R)** Wiring rule in full: pools, bleed, chemicals appended, per-module genomes drawn as a batch.
13. **(R)** P losses in full: term normalisation, VICReg over 128 frames, 8-bit replay, the inverse term on the current transition only.
14. **(R)** Critical-period rule (A2) written out, including the maturity amendment and the bottom-up condition.
15. **(R)** Outlook term: head architecture, target standardisation, the replay rule, and its Adam counter.
16. **(R)** F gain control (A1) in full: it normalises both F's input and its target, so ERV and F's error are in normalised units.
17. **(R)** Core formulas: ERV, NORM, boredom, TEMP, the exact slow-P and strain rules, DA (one step late, input only), regime and inhibition, and the chemical order. v0 called DA "the critic's TD error" as if it were used; nothing learns from it.
18. **(R)** Homeostasis rule; the axon readout is fixed.
19. **(R)** PPO in full: the value loss per V cell, summed; vote entropy; no value clipping; advantages normalised per module; a fresh permutation per epoch; the clip covers cell parameters only; the gate cost is in the same loss.
20. **(R)** Adam: the fused path with per-unit step counters. v0's G5 "bias correction as Python floats per step count" describes a reference path that did not run (CONFLICT).
21. Step order rewritten from the code (v0's was approximate): PPO at the start of act; P learns before F; the core runs after F; homeostasis last.
22. Random generators and initialisation written out (4.14).
23. Section 5 filled from the code and measured on the reference machine on 2026-12-15. 2,000-step runs with both reference configs: 11.6 and 12.0 steps/s, peak 1.32 GB.
24. **(R)** Resume doesn't replay the serve stream; it is a fresh game with a reseeded generator. v0 said "must replay the same serve stream" (CONFLICT); the code's behaviour is documented.
25. **(R)** Frozen-test semantics of "learning off" written out (6.2, N57).
26. Junk-aversion measure defined (6.3): windows, calm baseline, 5,000-step blocks, and the reference values.
27. Calibration table: values checked against the stored baselines of the old environment; the parked curve, the target heights and the tracker rule added.
28. Checkpoint every 50,000 steps kept from v0, with a note that the references used 100,000; the checkpoint's contents are listed.
29. Section 9: no EXTRACT left; rows M15–M17, E12 and H1–H4 added; W1–W3 pending.
30. Section 10: sharing the card cut each run to about 6.3 steps/s in the old runs, so running both together saves little; the budget table is updated.
31. Section 10a written (N1–N59).
32. Section 8: added a status line (the plug test has not run).
33. **(R)** Answers to the fresh reader added in place (10c). The result-relevant ones:
    - F's button input is a_t, taken directly;
    - homeostasis acts on axon outputs only;
    - each frozen-test arm restores afresh, and the module's reset touches only the frame;
    - the judged aversion window is lags 0–19;
    - log σ² is hard-clamped;
    - F trains one step at a time.
34. Notation: the axon matrix is renamed R_ax; "output lines" means A's logit slots only.
35. **(R)** Answers to the second fresh reader (10c, pass 2). The result-relevant ones:
    - the frozen test samples the button exactly as training does, never the argmax; a greedy test would change every play mark;
    - the P term divisors are floored at 10⁻⁴ and the stored means are not, which corrects the first v1 wording.
    - The rest are clarifications that change nothing the code does:
      - the shared replay samples;
      - who reads through the string;
      - the EMA update orders;
      - empty aversion blocks;
      - which calibration rows are pass criteria;
      - frame numbering;
      - the generators' scope.

**Remarks on the pre-registered sections (not edited; the user's call):**
- **Section 1, item 3, "after a brief attractive phase":**
  - In both reference runs, with the junk from step 0, the junk was already aversive in the first 5,000-step block: R in the 20 steps from a miss minus from a hit was −8.1 to −11.2 SD on bars and −14.0 to −18.7 SD on pixels, and it stayed negative.
  - The +1.5 SD attractive contact was measured in the old pixel lineage, which met the junk only after 100k quiet steps (PONG_LONG).
  - Section 7 doesn't test this phase. Either drop "after a brief attractive phase" or add a test on the first few thousand steps.
- **Section 11, item 3, "as the bars reference ran":**
  - The bars + outlook reference (`dishvalue_s300`) wasn't in one piece. It was resumed twice from its 400k checkpoint (a Windows file lock at 420k, a reboot at 444.6k), each time with a fresh game and a reseeded serve stream.
  - The pixel + outlook reference and the earlier bars run without the term did run in one piece.
  - The plan is unaffected, but R1's reference includes one restart.
- **Section 7:** every quoted reference number matches the reports. R2's module 2 shows z 3.0 rounded; the report counts it as not clearing z > 3, which agrees with "2 of 4".
  - The junk-aversion marks (R1.4, R2.2) are far from their bar in the references (bars −4.5 to −5.3 SD, pixels −2.9 to −3.3 SD against a bar of −1). They test that the mechanism is present, not its strength.
  - R2.2, "junk aversion as in R1", is read here as R1's mark 4 in full, including "in at least 3 of 4 modules". The pixel reference passes under either reading (all 4 modules). Please confirm.
- **Request 3 (plug test):** not run in this session, so W1–W3 are pending and section 8 does not apply yet.
- **Request 1d (fresh-reader check):** see 10c.

---

## 10c. Fresh-reader check

- **How the check was run:** a separate agent was given only a copy of this spec in an empty folder, told to open nothing else, and asked to list every point where it would have to guess. It was instructed, not sandboxed.
- **Pass 1 (2026-12-15)** found 30 points. Each is answered in the section named, checked against the code.

| # | Point (importance) | Answer, and where |
|---|---|---|
| 1 | Which window is the judged junk-aversion window? (high) | lags 0–19, "during"; this is section 7's "20 steps after". Renamed the unjudged lags 20–59 to the "later" window (6.3) |
| 2 | Does F get a_t or a_{t−1}? (high) | a_t, taken directly, not from the read buffer (4.7, 4.1) |
| 3 | Does homeostasis act on logits or values? (high) | only on the 16 axon outputs (4.9); notation added |
| 4 | Frozen test: restore per arm? What does reset reset? (high) | fresh restore per (seed, arm); reset writes the frame only (4.13, 6.2) |
| 5 | Hard or soft clamp on log σ²? (medium) | hard clamp, zero gradient outside (4.4, 4.7) |
| 6 | P2/P3 inverse inputs at t? (medium) | the live sheet runs on the lower sheet's part of D_t; gradient through both halves (4.5) |
| 7 | Outlook target storage, normaliser order, sampling across modules? (medium) | stored standardised; normaliser updated, then applied; same ring positions for all modules (4.6) |
| 8 | F: one step, or BPTT? (medium) | one step; hidden state detached each step (4.7) |
| 9 | Calibration tolerance? (medium) | die ± 1.5 points, parked curve ± 2 points, mid-court 0, tracker 100; best height may vary (6.4) |
| 10 | Calibration environment? (medium) | junk on; 4 and 108 games (6.4) |
| 11 | Parked games, n, ties? (medium) | one environment of 108 games; n = the chosen height's 4 copies × 3 seeds; ties to the lowest top (6.2) |
| 12 | Section 1 item 3: judged? (medium) | not judged by section 7; report the first 5k block; the user decides (10b) |
| 13 | Trace row alignment? (medium) | row t = R_t and step t's hit or miss (6.3) |
| 14 | When do the core statistics start? (medium) | all from step 1; only bore and TEMP are gated (4.8) |
| 15 | Term-mean order, detach, granularity? (low) | updated first, then divides; no gradient; per (module, sheet, term) (4.5) |
| 16 | VICReg sampling details? (low) | with replacement, per module, may straddle a resume (4.5) |
| 17 | Slow P "running variance"? (low) | follow the formula; text corrected (4.8) |
| 18 | Regime EMA formulas? (low) | the normaliser's form (4.8) |
| 19 | Inhibition mean, bleed, PPO storage? (low) | plain mean from learn(t); all com edges; stored after the subtraction, before the gates (4.8) |
| 20 | Tempered entropy? Shared permutation? Bootstrap gates? (low) | tempered; one permutation for all modules; same gates and inhibition (4.11, 4.13) |
| 21 | Median rule, floor order, n? (low) | lower middle value, unfloored spreads, n from 1 (4.7) |
| 22 | Parent m before or after the update? (low) | before; all sheets updated at once (4.5) |
| 23 | Calm-play details? (low) | population SD; searched across blocks; whole −10…+59 span must fit; old blocks shifted by 60 (6.3) |
| 24 | Which arm do the marks use? 600k protocol? "Waits" metric? (low) | shown arm pooled over seeds; same protocol; waits defined (6.2) |
| 25 | Env seeding strings, reset draw, die seed? (low) | "<seed>:env"; reset takes one draw; die "<seed + 1000>:act"; no offset in tests (4.14) |
| 26 | Can V's bleed reach output lines? (low) | yes; table corrected (4.2) |
| 27 | Does F predict the change or the level? (low) | the next level; section 0 corrected |
| 28 | Parameter counts don't cross-check (low) | the F, V and A counts include their gates (4.1) |
| 29 | Which state is "the 500k checkpoint"? (low) | after learn(500,000) (6.1) |
| 30 | P and R each name two things (low) | notation note; the axon matrix renamed R_ax |

- **Pass 2 (2026-12-15):** a second fresh agent got the spec with pass 1's answers in place and was told not to raise them again. It found **no high-importance point**: 1 medium and 11 low. Each is answered in the section named, checked against the code.

| # | Point (importance) | Answer, and where |
|---|---|---|
| 1 | Frozen test: is the button sampled or the argmax? (medium) | sampled from softmax(z / TEMP) with the restored acting generator, as in training; never greedy (4.10, 6.2) |
| 2 | Do a module's three sheets share the VICReg sample and the 32 outlook targets? (low) | yes: one VICReg sample per module per step for all 3 sheets; one outlook draw per step for all sheets and modules (4.5, 4.6) |
| 3 | Is the 10⁻⁴ floor on the stored term mean or on the divisor? (low) | the divisor only; the EMA stays unfloored. This corrects v1's first wording (4.5, 4.6, N26, M12) |
| 4 | Which D_t does F read? What is the checkpoint's driver vector for? (low) | the D_t made in act(t); the stored vector only feeds the outlook log on the first step after a resume (6.1) |
| 5 | Do ERV and P2/P3 read through the string? The core's reads in the 4.1 table (low) | no, both take their inputs directly; added a "who reads through the string" list; the measurement lines are read by nobody; the core row now lists the com regions (4.1, 4.2) |
| 6 | Update order in homeostasis and gain control (low) | homeostasis: v uses δ from the old m, a uses the updated v, c the updated m (4.9). Gain control: the variance uses the updated, bias-corrected mean (4.7) |
| 7 | A block with no misses, hits or calm steps? (low) | undefined, left out of the mean; a module with no defined block fails; never happened in the references (6.3) |
| 8 | Does R2.2 "as in R1" include "3 of 4 modules"? (low) | read as R1's mark 4 in full, so yes. Section 7 is the user's, so this reading is listed for the user to confirm (10b) |
| 9 | Which calibration rows are pass criteria? (low) | only the four tolerances; the other rows are for diagnosis (6.4) |
| 10 | Fresh-serve counts per parked height don't add up (low) | the 2,000–2,300 figure holds near the walls only; mid-court tops get about 3,280 per seed; now given in full (6.4) |
| 11 | Frame k in 3.4 against the module's x_{k+1} (low) | numbering line added: the environment's frame k is the module's x_{k+1} (3.4) |
| 12 | Are the named generators per module or per run? (low) | one set per run, shared by the 4 modules, each draw made for all 4 at once; the outlook generators are on the CPU (4.14) |

- **No third pass:** Request 1d asks for one repeat when the first list is long, and pass 2 was that repeat. Its list was short and held nothing of high importance.

---

## 11. Decisions made in this draft — change if wrong

1. **Outlook term on in both runs,** because it is part of the final version.
2. **R2 runs to 600k but is judged at 500k,** because the only old pixel reference with the outlook term on is at 500k. 600k is reported as well.
3. **Junk from step 0, in one piece,** as the bars reference ran. The old pixel lineage had 100k quiet steps and three restarts first; the rebuild doesn't copy that history.
4. **The pixel pass mark is "reacts to the ball" (2 of 4 modules),** not "beats a parked paddle". Only one old module ever beat the parked paddle, and only without the outlook term.
5. **Publication runs use fixed roles,** whatever the plug test shows.
6. **The development rule for the plug test is the variant** that recruits only line-free progenitors. The rule as originally written produced only 2–12 actors.
