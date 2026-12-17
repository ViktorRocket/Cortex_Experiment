# References

**Status: incomplete.** The theory behind this module draws on about ten years of AI and neuroscience research. The author is still going through that and listing it here.
- **Section 1:** the experiment this project rebuilds.
- **Section 2:** where each technique named in the spec comes from. It says where a technique originated, not which papers shaped the author's thinking.
- **Section 3:** what is still to do, including the author's own reading list.

---

## 1. The experiment rebuilt

- **DishBrain.** Kagan, B. J., Kitchen, A. C., Tran, N. T., et al. (2022). In vitro neurons learn and exhibit sentience when embodied in a simulated game-world. *Neuron*, 110(23), 3952–3969. https://doi.org/10.1016/j.neuron.2022.09.001
  - The source of the Pong setup and the feedback protocol: unpredictable stimulation after a miss.
  - The module's "bars" screen plays the part of DishBrain's electrode encoding of the ball relative to the paddle.
- **The free-energy principle.** Friston, K. (2010). The free-energy principle: a unified brain theory? *Nature Reviews Neuroscience*, 11(2), 127–138. https://doi.org/10.1038/nrn2787
  - The theory usually given for DishBrain's result.
  - This project doesn't build that theory in. It builds a mechanism from local parts and measures what it does.

## 2. Where the named techniques come from

| Technique | Where it is used in the module | Origin |
|---|---|---|
| VICReg: keep outputs varied and decorrelated | P sheets | Bardes, A., Ponce, J., & LeCun, Y. (2022). VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning. *ICLR 2022*. arXiv:2105.04906 |
| Inverse dynamics as a feature learner ("which button caused this change?") | P sheets | Pathak, D., Agrawal, P., Efros, A. A., & Darrell, T. (2017). Curiosity-driven Exploration by Self-supervised Prediction. *ICML 2017*. arXiv:1705.05363 |
| Disagreement within an ensemble as curiosity | F groups and core | Pathak, D., Gandhi, D., & Gupta, A. (2019). Self-Supervised Exploration via Disagreement. *ICML 2019*. arXiv:1906.04161 |
| Bootstrap masks: ensemble members trained on different steps | F groups | Osband, I., Blundell, C., Pritzel, A., & Van Roy, B. (2016). Deep Exploration via Bootstrapped DQN. *NeurIPS 2016*. arXiv:1602.04621 |
| GRU recurrent cell | F, V and A cells | Cho, K., van Merriënboer, B., Gulcehre, C., et al. (2014). Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation. *EMNLP 2014*. arXiv:1406.1078 |
| PPO | V and A cells, on the module's own drive R | Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal Policy Optimization Algorithms. arXiv:1707.06347 |
| Generalized advantage estimation | V and A cells | Schulman, J., Moritz, P., Levine, S., Jordan, M., & Abbeel, P. (2016). High-Dimensional Continuous Control Using Generalized Advantage Estimation. *ICLR 2016*. arXiv:1506.02438 |
| Adam | every learning part | Kingma, D. P., & Ba, J. (2015). Adam: A Method for Stochastic Optimization. *ICLR 2015*. arXiv:1412.6980 |

## 3. To do

- [ ] **The research the theory draws on.** Compile it: roughly the last ten years of AI and neuroscience reading. Give each entry a line on what it contributed, or what it got wrong.
- [ ] **The article series.** Link the author's article series. [INTENTIONS](../SPEC_todo/INTENTIONS.md) takes the design principles from its Part 3.
- [ ] **Write to the author of a parallel line of work.** Two things to tell them:
  - the result on the "line" problem *(details to add)*;
  - the evidence from these runs that random connections work.
- [ ] **What that evidence is.** These runs show that random wiring is enough, not that it beats designed wiring. That comparison hasn't been run.
  - Every F, V and A cell reads a randomly drawn set of slots on the com string: 64 for F, and 128 plus random "bleed" for V and A.
  - Each cell's output passes through a fixed random orthonormal projection.
  - Both are drawn once and never changed.
  - With that wiring, 4 of 4 modules learn on bars.
- [ ] **Literature on random connectivity.** Collect it (for example reservoir computing and random features) to set the result against.
- [ ] **Earlier experiments.** Record the earlier experiments in this line of work and what each showed.
