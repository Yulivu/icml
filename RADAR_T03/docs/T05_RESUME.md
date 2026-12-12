# T05 Remote Resume

## First Boot

From the project root:

```bash
bash scripts/bootstrap_t05_remote.sh \
  /data/yuli/envs/radar-t05-312 \
  /data/yuli/projects/RADAR_T03/data \
  /data/yuli/projects/RADAR_T03/runs/t05_resume
```

The script:

1. clones the pinned RADAR vendor tree if needed;
2. creates the pinned Python environment if needed;
3. installs the RRNCO_radar package in editable mode;
4. downloads the three in-distribution NPZ files from the RRNCO dataset;
5. downloads the published T04 release and checks its byte size;
6. runs the T05 preflight and stops on any mismatch.

## Provenance And Existing Evidence

Register the existing GPG public key with GitHub first, then run:

```bash
export PYTHONPATH=src
python scripts/run_t05.py provenance \
  --run-dir /data/yuli/projects/RADAR_T03/runs/t05_resume

python scripts/run_t05.py t05b \
  --t04-ood-root /data/yuli/projects/RADAR_T03/runs/t05_resume/inputs/t04_release/ood_results \
  --run-dir /data/yuli/projects/RADAR_T03/runs/t05_resume
```

`T05A` remains `pending` until GitHub reports the commit as verified. `T05B`
does not require a GPU.

## GPU Stages

Run the seed-1 reproducibility screen only after T05A and T05B are reviewed:

```bash
export CUDA_VISIBLE_DEVICES=1
python scripts/run_t05.py t05c \
  --data-root /data/yuli/projects/RADAR_T03/data \
  --run-dir /data/yuli/projects/RADAR_T03/runs/t05_resume \
  --device-index 0 \
  --seed 1
```

The CLI only runs the next stage when the preceding frozen gate passes:

```bash
python scripts/run_t05.py t05d ...
python scripts/run_t05.py t05e ...
python scripts/run_t05.py finalize ...
```

An explicitly approved full sequence can be launched with:

```bash
python scripts/run_t05.py all \
  --data-root /data/yuli/projects/RADAR_T03/data \
  --run-dir /data/yuli/projects/RADAR_T03/runs/t05_resume \
  --t04-ood-root /data/yuli/projects/RADAR_T03/runs/t05_resume/inputs/t04_release/ood_results \
  --device-index 0 \
  --seed 1
```

## Resume Behavior

- Every completed batch is saved immediately.
- Re-running the same command skips existing `batch_*.npz` files and continues.
- Per-batch seeds are keyed by the absolute instance offset, so interrupted
  runs remain deterministic when resumed.
- `gates.json` and `RESULT.md` are regenerated from saved artifacts.

## Outputs

- `t05_preflight.json`
- `t05a_results.json`
- `t05b_results.json`
- `t05c_results.json`
- `t05d_results.json`
- `t05e_results.json`
- `per_instance_costs.csv`
- `gates.json`
- `RESULT.md`

The final package must exclude datasets and checkpoints.
