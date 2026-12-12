#!/usr/bin/env bash
set -euo pipefail

VENV="${1:-/data/yuli/envs/radar-t05-312}"
DATA_ROOT="${2:-/data/yuli/projects/RADAR_T03/data}"
RUN_DIR="${3:-/data/yuli/projects/RADAR_T03/runs/t05_resume}"
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENDOR="$PROJECT_ROOT/vendor/RADAR"
RELEASE_URL="https://github.com/Yulivu/icml/releases/download/radar-t04-20261204-v1/RADAR_T04_final_20261204.tar.gz"

if [ ! -d "$VENDOR/.git" ]; then
  mkdir -p "$PROJECT_ROOT/vendor"
  git clone https://github.com/yihang0410/RADAR.git "$VENDOR"
  git -C "$VENDOR" checkout a259579cd1cb34c786942defd24a36004aa301a6
fi

if [ ! -x "$VENV/bin/python" ]; then
  python3.12 -m venv "$VENV"
  "$VENV/bin/python" -m pip install --upgrade pip setuptools wheel
  "$VENV/bin/pip" install torch==2.7.0 torchvision==0.22.0 \
    --index-url https://download.pytorch.org/whl/cu128
  "$VENV/bin/pip" install -r "$PROJECT_ROOT/requirements-t05.lock.txt"
fi

"$VENV/bin/pip" install --no-deps -e "$VENDOR/RRNCO_radar"

mkdir -p "$DATA_ROOT/test_data/atsp" "$DATA_ROOT/test_data/rcvrp" \
  "$DATA_ROOT/test_data/rcvrptw" "$RUN_DIR"
HF_HUB_OFFLINE=0 "$VENV/bin/python" - <<PY
from huggingface_hub import hf_hub_download

paths = [
    "test_data/atsp/atsp_n100_seed3333_in_distribution.npz",
    "test_data/rcvrp/rcvrp_n100_seed3333_in_distribution.npz",
    "test_data/rcvrptw/rcvrptw_n100_seed3333_in_distribution.npz",
]
for path in paths:
    hf_hub_download(
        "ai4co/rrnco",
        path,
        repo_type="dataset",
        local_dir="$DATA_ROOT",
    )
PY

RELEASE_ARCHIVE="$RUN_DIR/inputs/RADAR_T04_final_20261204.tar.gz"
RELEASE_ROOT="$RUN_DIR/inputs/t04_release"
mkdir -p "$(dirname "$RELEASE_ARCHIVE")" "$RELEASE_ROOT"
if [ ! -f "$RELEASE_ARCHIVE" ]; then
  curl -fL "$RELEASE_URL" -o "$RELEASE_ARCHIVE"
fi
size="$(wc -c < "$RELEASE_ARCHIVE" | tr -d '[:space:]')"
if [ "$size" -ne 18096118 ]; then
  echo "Unexpected T04 release size: $size" >&2
  exit 1
fi
if [ ! -f "$RELEASE_ROOT/ood_results/ood_results.json" ]; then
  tar -xzf "$RELEASE_ARCHIVE" -C "$RELEASE_ROOT"
fi

PYTHONPATH="$PROJECT_ROOT/src" "$VENV/bin/python" "$PROJECT_ROOT/scripts/run_t05.py" preflight \
  --data-root "$DATA_ROOT" \
  --run-dir "$RUN_DIR"

echo "T05 environment ready"
echo "data_root=$DATA_ROOT"
echo "run_dir=$RUN_DIR"
echo "Next: $VENV/bin/python $PROJECT_ROOT/scripts/run_t05.py t05b --t04-ood-root $RELEASE_ROOT/ood_results --run-dir $RUN_DIR"
