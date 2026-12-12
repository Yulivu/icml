# T09 Supplement 2: Complete Taskbook, Redo SFT, and Two-Route Lookahead

Date: 2026-12-09 (Asia/Shanghai)

T09, Supplement 1 Revision 2, and this Supplement 2 are all in force. The
larger supplement number wins on conflict. T09 selection rules and formal
comparisons do not change. Before every start or restart, check the retained
stop conditions from Supplement 1 Revision 2.

## 0. T09 original

The T09 original is stored at `docs/T09_TASKBOOK.md`. In particular, the L
group definitions are in Section 5.2: L1 is GRPO, L3 is improved-solution SFT,
L4 is lookahead L_RO, L5 is static-expert lookahead, L6 changes the reward to
the improved cost, and L4-unw is the unweighted CVRP control.

## 1. Queue L: redo SFT

- The existing 2,000-example SFT models are not the required SFT data.
- Source order:
  1. owner SFT data with n <= 50 and fixed-seed sampling, up to 60,000
     examples per problem;
  2. if owner data is absent or download fails for more than one hour, use the
     owner generator and CPU labels (PyVRP 2 s for TSP/CVRP, PFSP IG 2 s).
- SFT data, the 2,000 RL examples, and test instances must be disjoint.
- Train answer-only loss with the existing AnswerOnlyCollator and explicit
  no-answer-token guard. Max length must fit complete prompt and answer and
  record truncation/skip counts, expected zero.
- Use the owner defaults, one epoch, merge LoRA. Use the first 200-step rate to
  estimate; if a problem would exceed eight hours, reduce that problem to a
  count that fits eight hours but not below 20,000. Record the count.
- Three problems may train concurrently. Evaluate all generated 500-instance
  sets and apply T09 `sft_ok`; on failure retrain once.
- All RL groups start from the new problem SFT model. CVRP L1 must be rerun;
  retain the completed old-2,000-example L1 as `pilot_old_sft`, excluded from
  decisions.
- Record the generation backend and all GRPO hyperparameters.

## 2. While waiting: old-SFT L4 pilot

- When GPU is free, run L4 on the old CVRP SFT with exactly the completed L1
  settings. Save steps 50 and 100 for the fast comparison.
- Evaluate as `pilot_old_sft`; it makes no formal decision.
- Yield to RL on the new SFT. If resource pressure appears, pause and preserve
  checkpoints.

## 3. Queue N: two-route cost decomposition

### 3.1 Tolerance

On real RADAR data, use relative tolerance
`|new A - old A| <= 1e-6 * c(teacher)` and use the same scale for UT1.
The observed float32 residuals therefore pass; do not switch to float64.

### 3.2 Exact decomposition

For CVRP/ACVRPTW:

`V(s) = C(u, r(u)) + sum_r R(r, U_r)`

- `C(u, r(u))`: from current u through the teacher route containing u until
  the first depot return.
- `R(r, U_r)`: from depot through the remaining customers of route r in
  follower order, with depot retries for feasibility.
- A candidate on another route affects only the current and candidate routes;
  candidates in the current route or depot affect only one route.
- ACVRPTW fallback states use whole-solution simulation and count
  `tw_fallback_count`. Verify that time resets at depot; otherwise ACVRPTW
  must retain whole-solution simulation and the report must say so.

Correctness gates are real-sample UT1 relative error `< 1e-6` and 1,000 random
state/candidate A comparisons at the same relative tolerance.

### 3.3 Fast timing and restart

- Use 16 participating solutions for W+SL, W+RO, and RO-seq.
- Stop the old W+RO and RO-seq runs; do not report unfinished results.
- Retest W+RO/W on the same eight ACVRP instances with alternating runs.
- If ratio > 1.3, use eight candidates and remeasure. Use one setting for all
  L_RO/L_SL groups. Restart W+RO and RO-seq and continue T09 Section 4.2.

## 4. GPU order

Queue N -> new SFT -> RL on new SFT -> old-SFT L4 pilot. Additional parallel
groups follow Supplement 1's measured resource rules.

## 5. Reporting

Include the required Supplement 1 fields plus:

- ACVRP and ACVRPTW W-versus-T07 W tuning-set mean-cost differences;
- SFT source, actual counts, truncation count, and training time per problem;
- W+RO/W per-round timing before and after the two-route decomposition.
