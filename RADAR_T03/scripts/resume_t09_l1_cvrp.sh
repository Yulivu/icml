#!/usr/bin/env bash
set -euo pipefail

ROOT=/data/yuli/code/RADAR_T03
RUN=/data/yuli/projects/RADAR_T03/runs/t09_20261208
PID_FILE="$RUN/l_grpo_L1_cvrp_full.pid"
OUT="$RUN/l/grpo/L1_cvrp_full"

if [[ -f "$PID_FILE" ]]; then
  pid="$(cat "$PID_FILE")"
  if kill -0 "$pid" 2>/dev/null; then
    echo "CVRP L1 already running as PID $pid"
    exit 0
  fi
fi

cd "$ROOT"
nohup env CUDA_VISIBLE_DEVICES=0 WANDB_MODE=offline HF_HUB_OFFLINE=1 \
  TOKENIZERS_PARALLELISM=false \
  /data/yuli/envs/t09-llm/bin/python scripts/t09_grpo_cvrp_l1.py \
  --repo /data/yuli/code/LLMCoSolver \
  --base-model /data/yuli/models/Llama-3.2-3B-Instruct \
  --adapter "$RUN/l/sft_standard_answer_only_v2/cvrp" \
  --output-dir "$OUT" \
  --max-examples 2000 --max-steps -1 --num-generations 8 \
  > "$RUN/logs/l_grpo_L1_cvrp_full_resume.log" 2>&1 &
echo $! > "$PID_FILE"
echo "Started CVRP L1 resume as PID $(cat "$PID_FILE")"
