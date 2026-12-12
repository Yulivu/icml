"""Export the persisted T03 per-instance cost trajectories to CSV."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

PROBLEMS = ("atsp", "rcvrp", "rcvrptw")
GROUPS = (("S", "S_cached"), ("S_recache", "S"), ("E1", "E1"))


def load_final_costs(run_dir: Path, problem: str, folder: str) -> np.ndarray:
    paths = sorted((run_dir / "raw" / problem / folder).glob("batch_*.npz"))
    if len(paths) != 10:
        raise ValueError(f"{problem}/{folder}: found {len(paths)} batches, expected 10")
    batches = []
    for path in paths:
        with np.load(path) as payload:
            trajectory = payload["trajectory"]
        if trajectory.ndim != 2:
            raise ValueError(f"{path}: expected a 2-D trajectory, got {trajectory.shape}")
        batches.append(trajectory[:, -1])
    costs = np.concatenate(batches)
    if costs.shape != (1280,):
        raise ValueError(f"{problem}/{folder}: expected 1,280 instances, got {costs.shape}")
    if not np.isfinite(costs).all():
        raise ValueError(f"{problem}/{folder}: non-finite costs")
    return costs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    gates = json.loads((args.run_dir / "gates.json").read_text())
    rows = []
    for problem in PROBLEMS:
        costs = {label: load_final_costs(args.run_dir, problem, folder) for label, folder in GROUPS}
        e1_rounds = int(gates["problems"][problem]["E1"]["rounds"])
        for index in range(1280):
            rows.append(
                {
                    "problem": problem,
                    "instance_index": index,
                    "G_final_cost": "not_saved_in_t03",
                    "S_cached_final_cost": f"{costs['S'][index]:.6f}",
                    "S_recache_final_cost": f"{costs['S_recache'][index]:.6f}",
                    "E1_final_cost": f"{costs['E1'][index]:.6f}",
                    "E1_rounds": e1_rounds,
                }
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
