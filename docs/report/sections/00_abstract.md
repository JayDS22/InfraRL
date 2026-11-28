## Abstract

The central contribution of this work is methodological: for
reinforcement-learning systems validated on a structural simulator,
sensitivity analysis and external residual calibration are each
necessary but neither alone is sufficient to establish simulator
validity. Only together are they sufficient. We demonstrate this on
constrained LLM inference stack selection.

We cast per-request infrastructure selection (hardware, model,
precision, scaling policy) as a constrained Markov decision process
under hard quality, latency, and budget constraints, and compare eight
agents (random, hand-coded heuristic, context-free bandit, LinUCB,
D-LinUCB, tabular Q-learning, PPO, Lagrangian PPO) on a held-out test
split of 1000 synthetic request profiles. On the pre-recalibration
structural simulator (Table 2A), Lagrangian PPO leads meets_all at
0.650 at 2x vanilla PPO cost. A simulator-perturbation sensitivity
sweep (Section 7) establishes that this ranking is stable to
plus-or-minus 20 percent multiplicative perturbation per axis.

A follow-up calibration audit against 29 public references
(Section 6.4) finds single-stream decode throughput roughly 10x outside
that envelope. Re-running the same agents on the recalibrated simulator
(Table 2B) pivots the ranking: LinUCB wins meets_all (0.161), Lagrangian
PPO drops to fifth (0.068) while keeping the best raw quality (0.790).
This pivot is the empirical confirmation of the methodological claim:
ranking stable within the sensitivity envelope, unstable beyond it.

Two caveats frame how the magnitudes should be read. First, absolute
meets_all values in Table 2B are not operationally interpretable
because only 34.5 percent of synthetic profiles are satisfiable by any
1- or 2-tier stack under measured single-stream latency; the operative
claim is the policy ordering, not the raw numbers. Second, the
simulator is a structural model, not a calibrated digital twin for any
single production deployment.
