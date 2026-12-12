# T09 Supplement 4: Next-Agent Handoff

Date: 2026-12-10

This handoff transfers the live T09 Supplement 4 work without stopping or
restarting any current GPU0 process. The receiving agent should read this file,
then the authoritative task documents and live `RESULT.md`, and continue from
the exact PIDs and checkpoints below.

## 1. Connection and machine policy

Use the existing SSH alias from this Mac:

```bash
ssh haiyi-t09
```

The alias uses the existing `id_ed25519_haiyi` identity, port `42761`, and the
current remote host. Do not read, print, copy, regenerate, or paste private-key
contents. Do not print the resolved host name or IP in reports.

Remote paths:

- Code: `/data/yuli/code/RADAR_T03`
- Data: `/data/yuli/projects/RADAR_T03/data`
- Authoritative run/results:
  `/data/yuli/projects/RADAR_T03/runs/t09_20261208`
- Main remote report:
  `/data/yuli/projects/RADAR_T03/runs/t09_20261208/RESULT.md`
- Logs:
  `/data/yuli/projects/RADAR_T03/runs/t09_20261208/logs`

Local paths:

- Project:
  `/Users/yuli/Desktop/Research/projects/ICML_Best/RADAR_T03`
- Local result mirror:
  `/Users/yuli/Desktop/Research/projects/ICML_Best/RADAR_T03/runs/t09_20261208_progress/RESULT.md`
- Existing handoff:
  `/Users/yuli/Desktop/Research/projects/ICML_Best/RADAR_T03/docs/T09_HANDOFF_CURRENT.md`

Machine rules:

- Use GPU0 only.
- Never inspect, query, start work on, or interfere with GPU1.
- Do not delete, move, rename, overwrite, or prune existing failures,
  checkpoints, generated data, or logs.
- Do not lower any T09 threshold.
- Do not change T09 selection or comparison rules.
- Do not call SciencePal.
- Before any restart, check the stop conditions in Supplement 1 Section 1 and
  verify the exact PID/command. Never kill by broad process name.

## 2. Authoritative task documents

Read, in this order:

1. `docs/T09_TASKBOOK.md`
2. `docs/T09_SUPPLEMENT_1_REV2.md`
3. `docs/T09_SUPPLEMENT_2.md`
4. `docs/T09_SUPPLEMENT_3.md`
5. `docs/T09_SUPPLEMENT_4.md`
6. `runs/t09_20261208/RESULT.md`
7. this handoff

Conflicts are resolved by the higher supplement number. Supplement 4 currently
controls the immediate work.

## 3. Live GPU0 processes

Verified at handoff:

| Work | PID | State |
|---|---:|---|
| N-fast driver | `535438` | running |
| N-fast ACVRP W+RO child | `544837` | running, about 100% CPU |
| New TSP SFT | `581623` | running |
| New CVRP SFT | `581625` | running |
| New PFSP SFT | `586370` | running |
| Old L1 checkpoint evaluator | `581954` | running `L1@250` sequentially |

GPU0 occupancy was approximately `268,501 / 275,040 MiB = 97.6%`. Do not add
another GPU process in this state. The evaluator should release memory when it
finishes; an SFT job will also release memory when it completes.

Useful live check:

```bash
ssh haiyi-t09 '
  ps -o pid=,ppid=,stat=,etimes=,pcpu=,pmem=,cmd= \
    -p 535438,544837,581623,581625,586370,581954
  nvidia-smi -i 0 \
    --query-gpu=memory.used,memory.total,utilization.gpu \
    --format=csv,noheader,nounits
'
```

## 4. N-fast status and required reporting

Root:

`/data/yuli/projects/RADAR_T03/runs/t09_20261209_fast16`

Current status:

- ACVRP W: all `4/4` batch16 files are present.
- ACVRP W+RO: `3/4` batch16 files are present.
- Driver `535438` is still on ACVRP W+RO.
- After W+RO finishes, the same driver automatically runs ACVRPTW W and W+RO
  sequentially.
- Do not stop or restart this driver.

When ACVRP W+RO batch 4 appears, run:

```bash
ssh haiyi-t09 '
  cd /data/yuli/code/RADAR_T03
  PYTHONPATH=src /data/yuli/envs/radar-t05-312/bin/python \
    scripts/summarize_t09_nfast.py \
    --fast-root /data/yuli/projects/RADAR_T03/runs/t09_20261209_fast16 \
    --reference-file /data/yuli/projects/RADAR_T03/runs/t06_20261207/references/rcvrp/reference_solutions.npz \
    --problem rcvrp \
    --output-dir /data/yuli/projects/RADAR_T03/runs/t09_20261209_fast16/summary
'
```

Report this separately and briefly, per Supplement 3:

- Mean cost and reference gap for W and W+RO at 10%, 25%, 50%, and 100% rounds.
- Paired W+RO minus W difference at 100% and its 10,000-draw 95% bootstrap CI.
- Actual W+RO/W time-per-round ratio.
- Queue N cumulative single-card hours.

Do the same when ACVRPTW W/W+RO completes.

## 5. New SFT status

Output root:

`/data/yuli/projects/RADAR_T03/runs/t09_20261208/l/sft_standard_60k`

| Problem | PID | Current progress | Retained checkpoints | Planned steps |
|---|---:|---:|---|---:|
| TSP | `581623` | about `1,115/3,501` | every 50, through `checkpoint-1100` | 3,501 |
| CVRP | `581625` | about `1,139/3,506` | every 50, through `checkpoint-1100` | 3,506 |
| PFSP | `586370` | about `2,051/3,750` | every 50, through `checkpoint-2050` | 3,750 |

All three use:

- Answer-only cross-entropy.
- Owner defaults: LoRA rank/alpha `64/64`, bias `lora_only`.
- Batch `4`, gradient accumulation `4`.
- LR `2e-4`, one epoch, warmup `20`, weight decay `0.01`.
- `adamw_8bit`, maximum length `20,000`.
- Save every 50 optimizer steps, no save limit.
- Zero truncated and zero skipped examples.

The speed probe selected:

- TSP: 56,016 examples, projected `8.567 h`.
- CVRP: 56,096 examples, projected `8.555 h`.
- PFSP: all 60,000 examples, projected `4.634 h`.

If a process exits, inspect its log, `run.json`, latest `checkpoint-*`, and
`trainer_state.json`. Restart from the latest checkpoint; do not start over.

TSP/CVRP wrapper:

```bash
ssh haiyi-t09 'cd /data/yuli/code/RADAR_T03 && bash scripts/run_t09_sft_60k.sh'
```

The wrapper currently starts only TSP and CVRP. For PFSP, use the same
`scripts/t09_sft_standard.py` arguments recorded in:

`runs/t09_20261208/l/sft_standard_60k/pfsp/run.json`

and add `--resume`.

## 6. Data provenance and isolation

Generated test sets are complete:

`/data/yuli/projects/RADAR_T03/data/t09_generated/{tsp,cvrp,pfsp}/n{20,50,100}`

Each size has 500 instances, owner-format `test.json`, and
`reference_solutions.npz`.

SFT data:

- TSP: `data/t09_sft/tsp/train_tsp_60k.json`
- CVRP: `data/t09_sft/cvrp/train_cvrp_60k.json`
- PFSP: `data/t09_sft/pfsp/train_pfsp_60k_dedup.json`
- PFSP audit:
  `data/t09_sft/pfsp/train_pfsp_60k_dedup_meta.json`

Canonical-instance hash checks found zero TSP/CVRP overlap with test and RL
data. The available 3,200-record PFSP fallback is exactly the PFSP RL set and
was excluded from SFT. The final PFSP set contains 60,000 generated examples
after removing 500 test overlaps.

Preserve all earlier PFSP generated batches, including the two extra-seed
batches that were not used.

## 7. Old L1/L3/L4 fast results

Old CVRP SFT evaluation on 200 generated n=50 instances:

| Model | Feasible |
|---|---:|
| Old SFT | 15/200 |
| L3@50 | 0/200 |
| L3@100 | 0/200 |
| L4@50 | 0/200 |
| L4@100 | 0/200 |

The old L1 `checkpoint-50` and `checkpoint-100` no longer exist. The retained
old-L1 checkpoints are:

- `runs/t09_20261208/l/grpo/L1_cvrp_full/checkpoint-200`
- `runs/t09_20261208/l/grpo/L1_cvrp_full/checkpoint-250`

Current Supplement 4 Section 2.1 evaluator:

- PID `581954`
- JSON:
  `runs/t09_20261208/l/diagnosis/supp4_l1_checkpoints.json`
- `L1@200`: `0/200`, with 197 max-generation-length and 3 parse failures.
- `L1@250`: still running at handoff.

When `L1@250` completes:

1. Append both checkpoint rows to `RESULT.md`.
2. If `L1@250` is also `0/200`, record that the problem is in the base
   GRPO/generation path, skip Sections 2.2 and 2.3, and proceed to Section 2.4.
3. If `L1@250` is nonzero, execute Sections 2.2 and 2.3 in order.

The existing L1@200 samples mostly switch from owner-format
`Routes: [[...]]` to enumerated `Route 0`, `Route 1`, then continue into
reasoning and hit the 512-token evaluation limit. Keep the exact outputs.

## 8. Corrected L3/L4 implementation

Old failed implementation, retained as evidence:

`scripts/t09_grpo_cvrp_pilot.py`

Known defects:

- L3 teacher-forces the original `ground_truth`, not the improved feasible
  sample `ȳ`.
- L4 is only edge-cost weighting and does not implement T09 follower/A/w_t.

Prepared replacement:

`scripts/t09_grpo_cvrp_correct.py`

Implemented behavior:

- L3 target is the best improved feasible sample in each group.
- L3 contributes only for prompts with at least one feasible sample.
- L4 uses the existing sampled logits; it does not perform an extra L4 forward.
- L4 uses the GPU-batched follower, A values, and `w_t`.
- Checkpoints have no retention limit.

Only helper checks have passed:

- PyVRP improvement on one real CVRP RL instance.
- Route serialization and owner-format parsing.
- Numeric-token position mapping.
- Import of PyVRP and T09 stack together.

It has not completed a training step or passed Section 2.4. Test it with the
required 20-step short run before any formal group.

`src/radar_t03/t06_ls.py` now imports `rl4co` lazily so the LLM environment can
use the PyVRP bridge. Local PyVRP dependency symlinks are under:

`/data/yuli/projects/RADAR_T03/runtime/t09_pyvrp`

Launch environment:

```bash
PYTHONPATH=/data/yuli/projects/RADAR_T03/runtime/t09_pyvrp:/data/yuli/code/RADAR_T03/src
```

Do not run L3/L4 merely because the script exists. Section 2.4 controls whether
they are run and accepted.

## 9. Required Section 2.4 short test

After `L1@250` finishes and enough GPU memory is free:

1. Run old-SFT L3 for 20 steps.
2. Run old-SFT L4 for 20 steps.
3. Run old-SFT L1 for 20 steps as control.
4. Evaluate all three on the same first 200 generated CVRP n=50 instances,
   greedy decoding.
5. Preserve raw outputs and categories.

Acceptance:

```text
L3@20 feasible >= max(8, L1@20 / 2) out of 200
L4@20 feasible >= max(8, L1@20 / 2) out of 200
```

If either fails:

- Do not start new-SFT L2-L6.
- New-SFT L1 may start.
- Report the failure separately.

Use the existing evaluator:

`scripts/t09_eval_cvrp_outputs.py`

Use batch size 1 while GPU0 remains near capacity. The revised script supports
larger batches, but memory is the limiting resource.

## 10. N formal groups after the current bottleneck

The old formal W+RO and RO-seq runs were stopped and are not reportable.
W+SL must be inspected again before restarting anything.

After N-fast and new SFT pressure drops:

1. Alternately measure the ACVRP two-route-decomposed W+RO and W time per round
   on the required eight instances.
2. If ratio `<= 1.3`, keep 16 candidates.
3. If ratio `> 1.3`, switch to 8 candidates and remeasure.
4. Start formal W+RO and RO-seq.
5. Continue the rest of T09 Section 4.

The current two-route ACVRP implementation passes relative-tolerance checks.
ACVRPTW still uses whole-solution simulation until its incorrect
1000/1000 fallback classification is fixed. Do not claim ACVRPTW
two-route decomposition is valid yet.

## 11. GPU-hour accounting at handoff

Observed/log-derived, not a final accounting:

- Queue N: about `31.96` process-equivalent single-GPU hours.
- SFT: about `8.31` process-equivalent hours across the three simultaneous
  jobs; actual shared-card wall time is about `2.89 h`.
- RL training: about `26.53 h` total, consisting of old L1 `8.39 h` and the
  old L3/L4 pilot logs about `18.14 h`.
- Current L1 diagnostic evaluator: about `2.85 h`, separate from RL training.

Because tasks overlap on one card, do not describe the sum of process-equivalent
hours as exclusive card wall time. Label estimates explicitly.

Current approximate rates:

- TSP SFT: about `470` optimizer steps/hour.
- CVRP SFT: about `480` optimizer steps/hour.
- PFSP SFT: about `912` optimizer steps/hour.
- N-fast: still on ACVRP W+RO batch 4 of 4.

## 12. Stop conditions

Before every restart, check Supplement 1 Section 1:

- Stop if UT1, UT3, or UT4 fails.
- If one error remains unfixed for one hour:
  - if it affects one group, mark that group `not_run` and continue;
  - if it affects everything, stop and report.
- Stop Queue N on NaN, infinity, or an illegal route.
- Mark a Queue L group `failed` on NaN training loss and continue the next
  group.

No current process has reported one of these stop conditions.

## 13. Reporting requirements

Write every completed item to the remote `RESULT.md`. Sync the local mirror when
convenient, but the remote file is authoritative.

Every status report must include:

- Queue N, SFT, and RL cumulative hours, clearly labeled observed/estimated.
- Current concurrent groups.
- Steps/hour for each active training group.
- Whether N-fast, `L1@250`, or any SFT group completed.

Send a separate short report immediately when:

- ACVRP N-fast W/W+RO completes.
- ACVRPTW N-fast W/W+RO completes.
- All of Supplement 4 Section 2 completes.

## 14. Short prompt for the receiving agent

```text
接手 T09 补充 4 的正在运行工作。先读：
1) /Users/yuli/Desktop/Research/projects/ICML_Best/RADAR_T03/docs/T09_HANDOFF_NEXT_AGENT.md
2) docs/T09_TASKBOOK.md
3) docs/T09_SUPPLEMENT_1_REV2.md
4) docs/T09_SUPPLEMENT_2.md
5) docs/T09_SUPPLEMENT_3.md
6) docs/T09_SUPPLEMENT_4.md
7) runs/t09_20261208/RESULT.md

通过 `ssh haiyi-t09` 连接；只用 GPU0，绝不查看或干预 GPU1。不要读或打印私钥内容，不调用 SciencePal，不删除/覆盖现有失败日志和检查点，不降低阈值，不修改 T09 选择规则。先核对精确 PID、日志、GPU0 显存和停止条件，再继续。

不要重启当前 N-fast PID 535438/child 544837、SFT PID 581623/581625/586370 或 L1 评测 PID 581954，除非确认对应进程已经退出且需要从最新检查点恢复。当前 GPU0 已约 97.6% 满，先等 L1@250 评测结束释放显存。L1@200 是 0/200；L1@250 完成后按补充 4 决定是否跳过 2.2/2.3 并做 2.4。N-fast ACVRP W 已完成 4/4，W+RO 为 3/4；第4批出现后运行 summarizer 并单独汇报。每次汇报都带 Queue N、SFT、RL 三部分累计单卡小时，以及当前各组每小时步数。
```
