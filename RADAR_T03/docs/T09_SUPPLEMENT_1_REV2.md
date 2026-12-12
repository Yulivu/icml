# T09 Supplement 1 Revision 2

Date: 2026-12-09 (Asia/Shanghai)

This revision supersedes the budget table and over-budget stopping rule in the
previous T09 Supplement 1. T09 definitions, selection rules, comparisons, and
all other conditions remain unchanged. Do not edit the prior taskbook; this file
is the append-only revision.

## 1. Card policy

- Cancel the per-part time caps, the 85 single-card-hour stop, and the fallback
  shrink order. Every group must finish.
- Record single-card hours but do not stop on total usage.
- Preserve only these stop conditions:
  - stop if UT1, UT3, or UT4 fails;
  - if one error is not fixed within one hour, mark only the affected group
    `not_run` and continue; if all work is blocked, stop and report;
  - stop Queue N if NaN, infinity, or an illegal route appears; do not delete
    the failed result;
  - for a Queue L group with NaN training loss, mark that group `failed` and
    continue to the next group.
- CPU priority: Queue N LS first, then RL improvers, then reference solving.
  Record actual process counts.

## 2. Queue N

W+RO, W+SL, and RO-seq are the main N groups and cannot remain
`not_reportable`.

### 2.1 Timing

On ACVRP, use 8 instances and 3 W+SL rounds. Separate sampling, LS/ILS, state
construction, follower action or A computation, and new-loss forward/backward.
Write the breakdown to `RESULT.md`.

### 2.2 Fast tensor implementation

- Reuse the EAS sampling log-softmax already in the graph. Never replay a
  decoder forward.
- Batch over instance x participating solutions x steps x candidates. Python
  loops are allowed only over routes or a fixed follower horizon.
- Compute visit times `vt` once per solution. At state `s_t`, an unvisited point
  has `vt >= t`.
- TSP/ATSP: use prefix-max and searchsorted. VRP/ACVRPTW: use per-route
  prefix-max/searchsorted, batched capacity and time-window checks, and only
  the two affected routes where possible.
- Use the T09 closed form for TSP/ATSP; use batched follower V for VRP.
- Required gates:
  - actual-sample UT1 relative error `< 1e-6`;
  - 1,000 random `(state, candidate)` pairs match the legacy per-item A values
    at `< 1e-6`.
  - Do not relax either threshold.

### 2.3 Timing ratio

Alternate W+RO and W on the same 8 ACVRP instances.

- ratio `<= 1.3`: keep T09 settings;
- ratio `> 1.3`: use 16 participating solutions for every L_RO/L_SL group;
- if still `> 1.3`: use 8 candidates.

Use one final setting for all affected groups and record it. Keep round matching
per T09.

### 2.4 Order

Run timing, fast implementation, and correctness gates first. Then run W+RO,
W+SL, RO-seq, the Section 4.2 controls, and Sections 4.3/4.4. Record the tuning
mean-cost drift between this W and T07 W.

## 3. Queue L data and SFT

- Generate with the owner generators: TSP, CVRP, PFSP; n=20/50/100; 500
  instances each; fixed seeds and recorded references.
- PyVRP for TSP/CVRP: 10 s for n=20/50, 20 s for n=100. PFSP: iterated greedy,
  10 s per instance.
- Generate on CPU now, in parallel with GPU work, with per-instance recovery.
- Evaluate the three answer-only SFT adapters on the completed 500-instance
  sets and decide `sft_ok`.
- If TSP/PFSP fails, retrain once under T09 and use the retrained adapter for
  every group on that problem.
- Every CVRP group starts from the current CVRP SFT model regardless of
  `sft_ok`; CVRP L1 must not be retrained.

## 4. One-card parallelism

- RL groups are independent and all start from their problem SFT model.
- Start CVRP L4 alongside the still-running work when L4's exact T09 definition
  is available.
- Keep prompts per update and `G` per prompt unchanged. Increase only the
  per-device micro-batch and generation batch, reducing gradient accumulation
  so the mathematical update is equivalent. Target about 80% GPU memory.
- CVRP L1 keeps its completed/original setting. Record new values from L4
  onward.
- After two tasks are stable, measure steps/hour for each. Add the next group
  in order only if every task retains at least 60% of its solo throughput.
- Stop adding groups when memory reaches 80%, total steps/hour stops
  increasing, or CPU improvers leave the GPU waiting.
- On OOM, halve the newly added RL micro-batch first; if needed, pause only the
  last added group. Do not pause Queue N.
- Queue N and Queue L run together. Measure N timing ratios by alternation.

Required RL order:

`CVRP L1 -> L4 -> L3 -> TSP L1 -> L4 -> L3 -> PFSP L1 -> L4 -> L3 -> CVRP L2 -> L5 -> L6 -> L4-unw`

## 5. Reporting

- Append one progress row to `RESULT.md` whenever a group finishes, including
  result and runtime.
- Every report must include cumulative single-card hours split into Queue N,
  SFT, and RL, plus the active groups and measured steps/hour for each.
