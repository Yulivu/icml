#!/usr/bin/env python3
"""Summarize the T09 N-fast W vs W+RO pilot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def load_group(root: Path, group: str, problem: str) -> tuple[np.ndarray, np.ndarray]:
    directory = root / "n" / group / problem
    paths = sorted(directory.glob("batch_*.npz"))
    if not paths:
        raise FileNotFoundError(directory)
    trajectories = []
    indices = []
    for path in paths:
        with np.load(path) as payload:
            trajectories.append(payload["trajectory"])
            indices.append(payload["instance_indices"])
    order = np.concatenate(indices)
    sort = np.argsort(order)
    return np.concatenate(trajectories, axis=0)[sort], order[sort]


def bootstrap(values: np.ndarray, seed: int = 20261209) -> list[float]:
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(10000, values.size), replace=True).mean(axis=1)
    return [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast-root", type=Path, required=True)
    parser.add_argument("--reference-file", type=Path, required=True)
    parser.add_argument("--problem", choices=("rcvrp", "rcvrptw"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    w, w_indices = load_group(args.fast_root, "W", args.problem)
    ro, ro_indices = load_group(args.fast_root, "W+RO", args.problem)
    if not np.array_equal(w_indices, ro_indices):
        raise RuntimeError("W and W+RO instance order differs")
    references = np.load(args.reference_file)["costs"][: w.shape[0]]
    rounds = w.shape[1]
    checkpoints = sorted(
        set(
            max(0, min(rounds - 1, int(rounds * fraction) - 1))
            for fraction in (0.10, 0.25, 0.50, 1.00)
        )
    )
    output = {
        "stage": "pilot_fast",
        "problem": args.problem,
        "instances": int(w.shape[0]),
        "rounds": int(rounds),
        "checkpoints": {},
    }
    for checkpoint in checkpoints:
        w_costs = w[:, checkpoint]
        ro_costs = ro[:, checkpoint]
        output["checkpoints"][str(checkpoint + 1)] = {
            "W_mean_cost": float(w_costs.mean()),
            "W_gap_percent": float(((w_costs - references) / references * 100).mean()),
            "W_RO_mean_cost": float(ro_costs.mean()),
            "W_RO_gap_percent": float(((ro_costs - references) / references * 100).mean()),
            "paired_ro_minus_w": float((ro_costs - w_costs).mean()),
            "paired_ro_minus_w_ci95": bootstrap(ro_costs - w_costs),
        }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / f"nfast_{args.problem}.json"
    output_path.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
