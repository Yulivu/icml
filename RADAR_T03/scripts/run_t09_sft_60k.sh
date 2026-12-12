#!/usr/bin/env bash
set -euo pipefail

repo=/data/yuli/code/RADAR_T03
run=/data/yuli/projects/RADAR_T03/runs/t09_20261208
data=/data/yuli/projects/RADAR_T03/data/t09_sft
python=/data/yuli/envs/t09-llm/bin/python
model=/data/yuli/models/Llama-3.2-3B-Instruct
output="$run/l/sft_standard_60k"
mkdir -p "$output" "$run/logs"

start_one() {
  local problem=$1
  local train_file=$2
  local pid_file="$output/${problem}.pid"
  local log_file="$run/logs/sft_60k_${problem}.log"
  if [[ -f "$pid_file" ]] && kill -0 "$(cat "$pid_file")" 2>/dev/null; then
    echo "$problem already running as PID $(cat "$pid_file")"
    return
  fi
  nohup env CUDA_VISIBLE_DEVICES=0 WANDB_MODE=offline HF_HUB_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false PYTHONPATH="$repo/src" \
    "$python" "$repo/scripts/t09_sft_standard.py" \
      --repo /data/yuli/code/LLMCoSolver \
      --model "$model" \
      --problem "$problem" \
      --train-file "$train_file" \
      --output-dir "$output/$problem" \
      --max-length 20000 \
      --batch-size 4 \
      --grad-accum 4 \
      --epochs 1 \
      --learning-rate 2e-4 \
      --warmup-steps 20 \
      --weight-decay 0.01 \
      --lora-r 64 \
      --lora-alpha 64 \
      --lora-dropout 0.0 \
      --bias lora_only \
      --optim adamw_8bit \
      --logging-steps 10 \
      --save-steps 50 \
      --seed 42 \
      --probe-steps 200 \
      --auto-budget-hours 8 \
      --min-examples 20000 \
      --resume \
    >"$log_file" 2>&1 &
  echo $! >"$pid_file"
  echo "$problem started as PID $(cat "$pid_file")"
}

start_one tsp "$data/tsp/train_tsp_60k.json"
start_one cvrp "$data/cvrp/train_cvrp_60k.json"
