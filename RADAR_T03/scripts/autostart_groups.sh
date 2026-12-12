#!/usr/bin/env bash
set -euo pipefail

wait_pid="$1"
run_dir="$2"
python_bin="$3"
repo_dir="$4"

while kill -0 "$wait_pid" 2>/dev/null; do
  sleep 30
done

test -s "$run_dir/timing.json"
cd "$repo_dir"

for group in S E1 E2; do
  nohup env \
    HF_HUB_OFFLINE=1 \
    CUDA_VISIBLE_DEVICES=1 \
    PYTHONPATH="$repo_dir/src" \
    "$python_bin" scripts/run_t03.py \
      --data-root /data/yuli/projects/RADAR_T03/data \
      --run-dir "$run_dir" \
      --device-index 0 \
      group --group "$group" \
      > "$run_dir/run_group_${group}.log" 2>&1 < /dev/null &
  echo "$!" > "$run_dir/${group}.pid"
done

pids=(
  "$(cat "$run_dir/S.pid")"
  "$(cat "$run_dir/E1.pid")"
  "$(cat "$run_dir/E2.pid")"
)
nohup env PYTHONPATH="$repo_dir/src" \
  "$python_bin" scripts/wait_groups_and_finalize.py \
  --pids "${pids[@]}" \
  --run-dir "$run_dir" \
  > "$run_dir/finalizer.log" 2>&1 < /dev/null &
echo "$!" > "$run_dir/finalizer.pid"
