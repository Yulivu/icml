# T09 Supplement 3: Fast Signals

Date: 2026-12-09 (Asia/Shanghai)

T09, Supplement 1 Revision 2, and Supplement 2 remain in force. This file is
the higher-numbered revision. T09 selection rules and formal comparisons do not
change. The two runs below are pilots and are recorded as `pilot_fast`; they
must not enter any T09 decision.

Before every start or restart, check the retained stop conditions in Supplement
1 Revision 2.

## 1. Priority

Resource priority is:

1. N-fast and L-fast;
2. formal Queue N;
3. new SFT training;
4. RL on the new SFT.

The two-route implementation, SFT data download/generation, and CPU reference
labels do not consume the GPU and run concurrently without waiting for the
fast signals.

## 2. N-fast

- Start immediately; do not wait for the two-route implementation.
- Use 16 participating solutions and 16 candidates.
- ACVRP and ACVRPTW, tuning instances 1-64.
- Use the same number of rounds as W. Do not time-align rounds.
- Compare paired W and W+RO on the same 64 instances using the same code and
  seeds; rerun W if necessary.
- Record mean costs and reference gaps at 10%, 25%, 50%, and 100% of rounds.
- At 100%, record the paired W+RO minus W difference and a 10,000-resample
  95% bootstrap interval.
- Record actual W+RO/W per-round time ratio.
- When formal W+SL has results on these 64 instances, record the same
  quantities.

## 3. L-fast

- Start from the old 2,000-example CVRP SFT model with the completed old L1
  settings.
- Run L4 and L3 concurrently for 100 optimization steps, saving checkpoints at
  steps 50 and 100.
- Reuse the old L1 checkpoints at steps 50 and 100.
- Greedy-evaluate old SFT, L1, L3, and L4 at steps 50 and 100 on the first 200
  CVRP n=50 generated instances.
- Record feasibility, gap on feasible instances, and paired gap differences
  with 10,000-resample 95% bootstrap intervals over instances feasible for both
  models. Record the paired instance count.
- After evaluation, when GPU is free, continue L4 to step 250 as the complete
  pilot from Supplement 2. It yields to RL on the new SFT.

## 4. Formal RL throughput

- On the new SFT training data, find the maximum tokenized length of valid
  answers. Set every group's maximum generation length to 1.25 times that
  value.
- Treat outputs above the length as infeasible.
- Record per-group truncation rate.

## 5. Reporting

Report N-fast and L-fast separately as soon as each result exists. Each report
must contain the fields above and single-card hours consumed.
