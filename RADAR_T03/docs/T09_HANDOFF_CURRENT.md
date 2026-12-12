# T09 Current Handoff

Date: 2026-12-09 (Asia/Shanghai)

Continue from this file in a new thread. The old thread is archival after handoff.

## Paths and access

- Local project: `/Users/yuli/Desktop/Research/projects/ICML_Best/RADAR_T03`
- Remote project: `/data/yuli/code/RADAR_T03`
- Remote run: `/data/yuli/projects/RADAR_T03/runs/t09_20261208`
- Existing SSH key name: `id_ed25519_haiyi`; use the existing remote session details already supplied by the user.
- GPU in use: GPU0 only. Do not inspect or touch GPU1.

## Completed

- UT1-UT4 pass. UT1 residuals are exactly `0.0` for ATSP, TSP, ACVRP, CVRP, ACVRPTW, PFSP. UT1 costs use `radar_action_cost` and `pfsp_makespan` independently. UT4 simulation does not call the closed-form path; max error `0.0`.
- RADAR triangle measurements (1,000,000 triples per instance):
  - ATSP in-distribution `2.716216%`, OOD `2.787396%`
  - ACVRP in-distribution `2.717151%`, cluster `4.945760%`, OOD `2.788078%`
  - ACVRPTW in-distribution `2.718446%`, OOD `2.788078%`
- Actual-route single-step bound checks:
  - ATSP `663/25,600 = 2.589844%`
  - ACVRP `0/33,606 = 0%`
  - ACVRPTW `0/33,785 = 0%`
- W baselines, first 256 in-distribution instances:
  - ATSP `37.11765`, 98 rounds
  - ACVRP `68.29703`, 436 rounds
  - ACVRPTW `117.21039`, 230 rounds
- Answer-only SFT completed with `transformers` + `peft`, 2,000 examples, 1 epoch, max length 8192:
  - TSP: `train_loss=0.30267`
  - CVRP: `train_loss=0.48882`
  - PFSP: `train_loss=0.61155`; PFSP SFT train was missing, so owner RL `train_rl.json` was copied as a same-format fallback.
- TSP n50 greedy evaluation ran on only 3 available instances, `0/3` feasible. This is underpowered and cannot be used as the required 500-instance gate.
- CVRP n50 available: 4 instances; PFSP n50 available: 0. The generated 500-per-size test sets are still missing.
- CVRP L1 full GRPO completed:
  - 250/250 steps, `train_runtime=30208.79 s ≈ 8.39` single-card hours
  - checkpoints: `checkpoint-200`, `checkpoint-250`
  - standard stack: `transformers.generate`, PEFT LoRA, batch 8, gradient accumulation 8, `num_generations=8`, `max_prompt_length=8192`, `max_completion_length=1000`, `beta=0.05`, `learning_rate=1e-6`
  - output: `runs/t09_20261208/l/grpo/L1_cvrp_full`
- W+SL 8-instance × 3-round debug run completed: trajectory `8×3`, costs finite.

## Blocked / not reportable

- Formal ATSP W+RO and W+SL groups were each stopped after 60 minutes with no completed batch and marked `blocked/not_reportable`.
- The W+SL 8×3 debug has no component timing breakdown yet (sampling / LS/ILS / state construction / follower/A / loss forward-backward).
- Fast vectorized N implementation required by T09 Supplement 1 is not complete. The existing old path is too slow.
- TSP/CVRP/PFSP 500-per-size test data and reference solutions are not generated. This blocks a valid `sft_ok` and the required RL evaluation protocol.
- No final T09 `gates.json` exists.

## Priority for the new thread

1. Read `/Users/yuli/Desktop/Research/projects/ICML_Best/RADAR_T03/docs/T09_SUPPLEMENT_1.md` if present; otherwise the user's T09 Supplement 1 text is authoritative.
2. Start CPU generation of 500 instances for TSP/CVRP/PFSP at n=20/50/100 with fixed seeds using the owner's generators, and compute reference solutions with PyVRP/IG as specified. Do this in parallel with GPU work.
3. Implement the fully GPU-batched follower/A path:
   - reuse sampling log-softmax; no replay forward
   - vt and prefix-max/searchsorted for follower
   - vectorized TSP/ATSP closed form
   - vectorized VRP route-level V simulation
   - pass the 1,000-state/candidate comparison against the old path at `<1e-6`
4. Run the required 8-instance, 3-round W+SL timing breakdown on ACVRP, then measure W+RO/W timing ratio. If ratio >1.3 use 16 samples; if still >1.3 use 8 candidates.
5. Then run N groups: W+RO, W+SL, RO-seq, controls, confirmation and theory predictions per T09.
6. For L, evaluate the already trained answer-only SFT models on the generated 500-per-size sets; apply the conditional TSP/ PFSP retraining rule exactly. CVRP L1 is fixed and must remain the starting model for all CVRP RL groups.
7. Continue the RL order from the user's required sequence:
   `CVRP L1 (done) -> CVRP L4 -> CVRP L3 -> TSP L1 -> TSP L4 -> TSP L3 -> PFSP L1 -> PFSP L4 -> PFSP L3 -> CVRP L2 -> CVRP L5 -> CVRP L6 -> CVRP L4-unw`.
8. Use higher micro-batches/generation batches from the next group, target about 80% of GPU memory, and record all hyperparameter differences.

## Artifacts and links

- Local interim report: `/Users/yuli/Desktop/Research/projects/ICML_Best/RADAR_T03/runs/t09_20261208_progress/RESULT.md`
- Remote interim report: `/data/yuli/projects/RADAR_T03/runs/t09_20261208/RESULT.md`
- Resume helper for a future interrupted CVRP L1: `/Users/yuli/Desktop/Research/projects/ICML_Best/RADAR_T03/scripts/resume_t09_l1_cvrp.sh`
- GRPO checkpoints: `/data/yuli/projects/RADAR_T03/runs/t09_20261208/l/grpo/L1_cvrp_full/checkpoint-200` and `checkpoint-250`

## 2026-12-09 continuation state

- The tensor follower/A path is implemented in `src/radar_t03/t09_vector.py` and
  `lookahead_loss` no longer replays a decoder forward.
- Synthetic 1,000-pair comparison: TSP and CVRP max absolute error
  `9.5367431640625e-07`; both vector UT1 identities are the same value.
- Actual RADAR diagnostic residuals are float32 accumulation-order differences:
  ATSP `1.52587890625e-05`, ACVRP `4.57763671875e-05`. Inspected mismatch cases
  have matching completion routes. Do not describe these residuals as a strict
  `<1e-6` actual-data pass.
- ACVRP timing run:
  `/data/yuli/projects/RADAR_T03/runs/t09_20261209_timing/timing.json`.
  W+RO/W = `6.190474388580139`, so all L_RO/L_SL use 16 participating
  solutions. W+SL/W+RO/W three-round phase breakdown is in that JSON and in
  `RESULT.md`.
- ACVRP W+RO/W+SL/RO-seq v16 queue:
  PID `497116` (driver), current child PID `497117` at handoff, log
  `/data/yuli/projects/RADAR_T03/runs/t09_20261208/logs/n_rcvrp_ro_sl_seq_v16_fixed.log`.
  It uses GPU0 only and checkpoint batches under
  `runs/t09_20261208/n/{group}/rcvrp`.
- CPU test-set generation is active under
  `/data/yuli/projects/RADAR_T03/data/t09_generated/{tsp,cvrp,pfsp}/n{20,50,100}`.
  n=20 and n=50 are running; n=100 is queued. Each instance is one resumable
  JSONL record. `scripts/combine_t09_test_sets.py` creates `test.json` and
  `reference_solutions.npz` after a shard reaches 500.
- Before restarting any T09 job, check the Section 7 stop conditions and verify
  the exact PID/driver; do not inspect or touch GPU1.

Next actions:

1. Wait for the v16 ACVRP N queue and evaluate the first completed batch before
   expanding to other N groups.
2. Finish and combine all nine CPU sets; then evaluate the three SFT adapters on
   the 500-instance gates and decide `sft_ok`.
3. Continue RL in the required order: CVRP L4 -> L3 -> TSP L1 -> L4 -> L3 ->
   PFSP L1 -> L4 -> L3 -> CVRP L2 -> L5 -> L6 -> L4-unw.

## 2026-12-09 card-policy revision and parallel state

- The authoritative revision is `docs/T09_SUPPLEMENT_1_REV2.md`. The old
  budget caps are void; all groups must finish.
- All nine CPU test sets are complete at 500 instances each and have combined
  `test.json` and `reference_solutions.npz` files under
  `/data/yuli/projects/RADAR_T03/data/t09_generated/`.
- Queue N W+RO is running on GPU0 as driver PID `497116`, child PID `497117`;
  it has not completed its first 128-instance batch yet. Do not stop it.
- A 500-instance SFT n=50 evaluation queue is running concurrently on GPU0
  under PID `503920`, outputs in `runs/t09_20261208/l/eval_generated/`.
- CVRP L4 is not launched because the exact T09 definition of L4 is absent from
  the available repository and taskbooks. Do not substitute L1 or invent a
  loss. The RL order and required 80%-memory/step-rate protocol are otherwise
  fixed in the revision.

## 2026-12-09 completed taskbooks and fast pilots

- Authoritative files now present: `docs/T09_TASKBOOK.md`,
  `docs/T09_SUPPLEMENT_1_REV2.md`, `docs/T09_SUPPLEMENT_2.md`, and
  `docs/T09_SUPPLEMENT_3.md`. The L definitions are in T09 Section 5.2.
- N-fast fast16: driver PID `535438`, W rcvrp child PID `535440`; no batch16
  result yet at the last check.
- L-fast: L3 PID `526719`, L4 PID `529430`, both old CVRP SFT, target 100
  steps, checkpoints at 50 and 100. Current L3/L4 progress at the last check
  was about 11/6 steps. L4's rejected `4x16` attempt is preserved in logs; the
  current run uses `8x8`.
- SFT sampling: TSP `60,000`, CVRP `60,000`, PFSP `3,200` owner records.
  PFSP must be generated to at least 20,000 (prefer 60,000) before new SFT.
- Fast-signal monitor automation: `ebf51724-6168-4c96-b52c-f0b3e7c9d74a`,
  every 30 minutes. It must report N-fast and L-fast separately and then
  decide the next wake.

## 2026-12-10 Supplement 4 continuation

- The obsolete old-SFT L4 continuation was stopped by exact PID `571054`.
  `checkpoint-50`, `checkpoint-100`, and `checkpoint-150` remain under
  `runs/t09_20261209_fast/l_pilot/L4`. Do not resume that pilot.
- New owner-default answer-only SFT runs are active on GPU0:
  - TSP PID `581623`, 56,016 selected examples / 3,501 steps;
  - CVRP PID `581625`, 56,096 selected examples / 3,506 steps;
  - PFSP PID `586370`, all 60,000 examples / 3,750 steps.
  All use LoRA `64/64`, bias `lora_only`, batch `4x4`, LR `2e-4`, one epoch,
  maximum length 20,000, and retained checkpoints every 50 steps. All have
  `checkpoint-200`; preparation had zero truncated and zero skipped examples.
- TSP/CVRP SFT files have zero canonical-instance overlap with their generated
  n=50 test sets and RL files. The available 3,200-record PFSP owner fallback
  is identical to the PFSP RL file and was excluded. PFSP SFT uses 60,000
  generated, test/RL-disjoint examples from
  `data/t09_sft/pfsp/train_pfsp_60k_dedup.json`.
- L1 checkpoint audit: `L1@200` is `0/200` on generated CVRP n=50, comprising
  197 max-generation-length outputs and 3 parse failures. `L1@250` is still
  running in PID `581954`; the output is
  `runs/t09_20261208/l/diagnosis/supp4_l1_checkpoints.json`. Do not run 2.2 or
  2.3 if L1@250 is also zero.
- A separate corrected L3/L4 implementation is present at
  `scripts/t09_grpo_cvrp_correct.py`. It preserves the old failed pilot,
  uses the improved feasible route as L3 target, fits L3 only on prompts with
  a feasible sample, computes L4 from the existing sampled logits, and uses the
  follower/A/w_t path without another L4 forward. It has only passed helper
  import, route-improvement, format, and numeric-token position checks so far;
  it has not yet been trained or accepted.
- `src/radar_t03/t06_ls.py` now imports `rl4co` only inside functions that need
  it, so the T09 LLM environment can use the PyVRP local-search bridge.
  `runtime/t09_pyvrp` contains local symlinks to PyVRP dependencies.
- GPU0 memory reached about `255.6/275.0 GiB` with N-fast plus all three SFT
  jobs and the L1 evaluator. Do not add another GPU task in this state.
- Queue N is still N-fast: driver PID `535438`, ACVRP W+RO child PID `544837`.
  W has four completed batches; W+RO has three. N-fast elapsed observed time is
  about 19.9 single-GPU hours.
