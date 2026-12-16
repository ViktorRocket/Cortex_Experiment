# Intentions

**Read this first, in every session.** It says what this project is trying to do, so that no session "fixes" it into something else.
- If a proposed change conflicts with this file, stop and ask the user.
- This file changes only with the user.

---

## The goal

- **Investigate how a self-organising, mostly predictive system makes sense of a world it can only see and act in.** The system is built from local parts, each with its own simple rules.
- **The expectation: give it the visual input of any game and it should figure something out.** Pong and Pokémon are test worlds, not the point.
- **Find out which of the complications are actually needed, and why.** Every mechanism has to earn its place. Plug it out, and see what breaks.
- **It could be done other ways.** The point is to investigate it *this* way, and to record it accurately.

## What this is not

- **Not a game-playing agent.** Winning at Pong or Pokémon isn't the goal.
- **Not standard RL on the game's reward.** We know RL with a game score works. Plugging it in answers nothing here.
- **Not a race** for sample efficiency or state of the art.

---

## The electrode rule: the world and the module are separate

DishBrain's experimenters controlled the electrodes, not the neurons. The same holds here: we control the game side, and we can't reach into the module with a trick.

**The game side may choose, and must write down:**
- what the screen shows: raw pixels, or an encoding such as the bars;
- what happens after an event: the junk screen after a miss, a pause;
- the serve stream and the seeds.

**The module receives only:**
- the screen;
- the button it actually pressed.

**The module never receives:**
- the score, hits or misses, rewards or labels;
- game RAM;
- anything else that reaches into the module from outside.

The game state goes to the harness, for logging and judging only.

**Inside the module, every learning signal is the module's own:** its prediction errors, and the drive R built from them. The V and A cells use PPO to learn from that internal drive. That is a learning rule inside the module, not "plugging in RL": nothing in R comes from the game.

---

## Precooked and raw input

- **Precooked:** an encoding that hands the module a relation, such as the bars, which show the ball relative to the paddle. It's allowed, because DishBrain's electrodes did the same. It is always labelled "precooked".
- **Raw:** pixels from any game, with no encoding. This is the direction of the project.
- A result on precooked input is a stepping stone. It is never presented as a raw-input result.

---

## Design principles (from the article series, Part 3)

- **Modularity:** parts are interchangeable, or can be reconfigured.
- **Noise resistance:** the system copes with bad data, bad transmission and background noise.
  - If it can't survive GPU noise, it won't survive brain noise. No result may depend on a bitwise-exact run.
- **Simplicity at the local level:** each part's inputs, outputs and learning rule can be explained in five minutes.
- **Local learning:** no gradient crosses between parts.
- **The user's working mantra:** "the solution is always in energy and entropy".

---

## How the work is done and recorded

- **Pass marks are fixed before a run.** Anything looked at afterwards is labelled post hoc.
- **Every result gets baselines:** a fair die, a die with the module's own habits, parked paddles, and the input hidden.
- **Flops are recorded as carefully as successes.** The notes files keep what changed and why.
- **When a result disappoints, report it.** Don't patch the world to make the module look good: no added reward, hints or labels.
- **Reproduce before improving.** A clean rebuild first reproduces the reference behaviour, including the parts that look like bugs, before anything is changed.
- **Claims say exactly what was shown.** For example: "it learns on bars with junk after a miss". Not "it learns *because* of the junk" until the silent control has run.

---

## When in doubt

- **A change that moves the project towards "an agent that wins the game" is the wrong direction.** The right direction is "a predictive system we understand". Ask the user.
- **A change on the game side** (a new encoding, a new feedback screen) is an experiment. Write down why, and label the result with it.
- **A change inside the module** (a new mechanism, a retuned constant) is a design change. Record it in the notes with its reason, and plan the test that shows whether it earns its place.

---

## Where we are (snapshot, 2026-12-15; update it when it changes)

- **Pong, bars + junk (precooked):** learns. 57% of fresh serves returned in the frozen test and 62.5% in the last 100k training steps, far above a die (13–15%) and the best parked paddle (~23%).
- **Pong, pixels + junk (raw):** reacts to the ball in 2 of 4 modules, but plays near parked-paddle level.
- **Not yet shown:** that the junk is what does the teaching. That needs the silent control: the same pause, without the junk.
- **Pokémon:** a separate project. First-life behaviour is at dice level, and the visual network questions are open.
- **Next:**
  1. plug test (roles grown by the development step, on bars);
  2. clean rebuild from the spec;
  3. runs R1 and R2;
  4. pause.
