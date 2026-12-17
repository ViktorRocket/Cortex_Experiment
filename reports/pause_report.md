# Pause report: R1 and R2 (spec section 7)

The rebuild was made from spec v1, with the pass marks fixed before the runs. Both runs pass every mark.
- **Where the numbers come from:** the `*_judgement.json` files next to this report, `runs/<run>/counts.jsonl` and the training traces.
- **Post hoc:** anything marked "post hoc" was looked at only after the runs.

## Verdict

| Run | Mark | Result | Verdict |
|---|---|---|---|
| R1 bars, 500k | R1.1 pooled ≥ 47.3% and above best parked, z > 3 | 58.9% (n 1,676) against parked 24.2%, z 26.9 | pass |
| | R1.2 shown − hidden, z > 3, in ≥ 3 of 4 | 4 of 4 (z 15.4–20.1) | pass |
| | R1.3 ≥ 35% in each half, in ≥ 3 of 4 | 3 of 4 (module 4: upper 27.3%) | pass |
| | R1.4 junk aversion < −1, in ≥ 3 of 4 | 4 of 4 (−4.8 to −5.2) | pass |
| R2 pixels, 500k | R2.1 shown − hidden, z > 3, in ≥ 2 of 4 | 3 of 4 (z 8.2–9.9) | pass |
| | R2.2 junk aversion < −1 (3 of 4, or any module) | 4 of 4 (−2.5 to −3.5) | pass under both readings |

## R1: bars + junk (precooked), 500k, frozen

| | Rebuild | Reference |
|---|---|---|
| Pooled, fresh serves | 58.9% (n 1,676) | 57.3% (n 2,702) |
| Shown, per module | 65.0 / 78.2 / 54.0 / 53.6% | 53.9 / 65.9 / 65.8 / 48.1% |
| Hidden, per module | 18.3 / 18.4 / 19.2 / 17.2% | 17–21% |
| Shown − hidden, points (z) | +46.7 (20.1), +59.8 (15.4), +34.8 (16.0), +36.4 (16.3) | n/a |
| Upper / lower half | 73/56, 68/88, 40/67, **27**/83% | every module ≥ 39% in each half |
| Best parked, out of sample | 24.2% (n 5,904; top edge 65) | 23.3% (top edge 11) |
| Die | 14.4% (n 7,064) | 13–15.5% |
| Training, first 100k | 25.4% | 26.4% |
| Training, 400–500k | 61.4% | 62.5% |
| Training crosses 50% | about 211k (20k rolling window) | about 220k |
| Junk aversion, 400–500k (SD) | −4.88, −5.23, −4.78, −4.81 | −4.5, −5.3, −4.8, −4.6 |
| Junk aversion, first 5k block | −8.6, −11.1, −7.6, −6.6 | −8.1 to −11.2 |

**Where each module waits** (paddle top edge on the first step after a junk screen; median, with quartiles), shown arm:
- module 1: 34 (9–54);
- module 2: 32 (19–54);
- module 3: 32 (19–61);
- module 4: 31 (19–49).

All four modules wait mid-court. In the hidden arm they drift to a wall or wander.

## R2: pixels + junk (raw), judged at 500k, frozen

| | Rebuild, 500k | Reference, 500k | Rebuild, 600k (reported) |
|---|---|---|---|
| Pooled, fresh serves | 31.4% (n 5,337) | 22.7% (n 6,118) | 23.4% (n 6,147) |
| Pooled vs best parked (24.2%) | z +8.5 | parked 23.3%, about level | z −1.1 |
| Shown − hidden, points (z), module 1 | +14.9 (9.5) | +10.1 (7.0) | +10.5 (6.7) |
| module 2 | +16.2 (9.9) | +4.2 (3.0) | +9.0 (6.1) |
| module 3 | +1.8 (1.1) | −2.3 | +1.3 (0.9) |
| module 4 | +13.2 (8.2) | +8.1 (6.0) | −0.5 (−0.4) |
| Modules clearing z > 3 | 3 of 4 | 2 of 4 | 2 of 4 |
| Junk aversion (SD) | −3.30, −3.14, −2.48, −3.47 (400–500k) | −3.3, −3.1, −2.9, −2.9 | −3.83, −3.29, −2.41, −3.49 (505–600k) |
| Junk aversion, first 5k block | −25.5, −14.4, −13.8, −12.6 | −14.0 to −18.7 | n/a |

**Where each module waits and which half it covers** (shown arm; median wait with quartiles; return rate upper / lower half):

| Module | 500k | 600k |
|---|---|---|
| 1 | 76 (70–76); 0 / 67%: bottom wall | 73 (55–76); 0 / 62%: bottom wall |
| 2 | 36 (9–61); 35 / 34%: both halves | 21 (9–34); 43 / 11%: upper |
| 3 | 27 (3–48); 36 / 17% | 3 (0–12); 38 / 0%: top wall |
| 4 | 73 (64–76); 0 / 66%: bottom wall | 0 (0–9); 37 / 0%: top wall |

Training play (pooled fresh serves) rose from 18.1% in the first 100k to 27.7% in 400–500k and 27.6% in 500–600k.

## What came out differently from the old runs

1. **R2 at 500k plays above the parked paddle.**
   - The rebuild returns 31.4% against 24.2% (z 8.5), and 3 modules use the ball where the reference had 2.
   - Section 1 item 2 ("play stays near parked-paddle level") holds at 600k but not at 500k.
   - Three of the four modules play one half only. Modules 1 and 4 sit at the bottom wall and return two thirds of lower-half serves, so the gain over the parked paddle comes from following the ball within that half.
2. **R2 slides back to parked level by 600k.**
   - Modules 3 and 4 move to the top wall. This is the corner camp the spec records from the old long pixel runs (N54).
   - Module 3 had repeated spells at the top wall all through 400–600k.
   - Module 4 waited at the top wall only from step 594,000 on, in 4 of the last 7 windows of 1,000 steps.
   - So the 600k frozen test is one snapshot of a policy that still drifts.
3. **R1's module 4 misses R1.3 on its own** (upper half 27.3%, n 256). The reference had every module at 39% or more in each half. The mark still passes at 3 of 4.
4. **Fewer fresh serves in R1** (n 1,676 against 2,702).
   - Fresh serves follow misses, so better rally play leaves fewer of them. Module 2 returns 89% of all arrivals in the frozen test and had only 124 fresh serves.
   - Module 2's pooled return rate is therefore the least certain of the four.
5. **The best parked paddle sits at 65 px, not 11 px.** This was found at calibration, before the runs.
   - The court is mirror-symmetric, and 65 is 11's mirror height for an 8 px paddle. The test `test_mirror_symmetry` checks this.
   - The rate, 24.2% against 23.3%, is within the calibration tolerance.
6. **Speed:** 13.5–13.7 steps/s, against the spec's 11.3–11.6.
   - Times: R1 trained in 10.2 h, R2 in 12.3 h, and each frozen judgement took 37–39 min.

## The two open questions

1. **R2.2, "3 of 4 modules"?** All 4 R2 modules are below −1, so the verdict is the same under either reading. The choice only matters for the record and future runs.
2. **Section 1 item 3, "after a brief attractive phase" (post hoc).** Neither run shows an attractive phase at any resolution checked. The junk is aversive from the first miss onward:
   - **Each module's first miss (steps 23–31):** R over the 20 junk steps is already below R before that miss. Bars: from +0.17–0.27 down to −0.06 to −0.38. Pixels: from +0.22–0.34 down to −0.32 to −0.52.
   - **500-step blocks over the first 5,000 steps:** every block with a value is negative, in both runs.
     - In the smallest blocks the pixel values reach −50 to −280 SD, because the calm SD is tiny there. Only the sign is meaningful at that size.
   - **Spec 10b:** both reference runs were also already aversive in the first 5k block.
   - So item 3's wording disagrees with the old runs and with the rebuild. Item 3's own claim, that "the junk becomes aversive with both inputs", holds.

## Gaps against INTENTIONS

- **Missing baseline:** INTENTIONS asks for "a die with the module's own habits". Spec 6.2 doesn't define one, so it wasn't run. The baselines that did run are the fair die, the parked paddles and the hidden screen.
- **What these runs don't show:** that the junk does the teaching. That still needs the silent control (the same pause, without the junk).
