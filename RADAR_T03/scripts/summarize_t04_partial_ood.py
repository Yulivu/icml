#!/usr/bin/env python3
"""Summarize an interrupted T04 OOD task from completed batch files."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

TASKS = {
    "rcvrp_new_cities": {
        "problem": "rcvrp",
        "data_file": "rcvrp_n100_seed3333_out_of_distribution.npz",
    },
    "rcvrp_new_point_distribution": {
        "problem": "rcvrp",
        "data_file": "rcvrp_n100_seed3333_in_distribution_cluster.npz",
    },
    "atsp_new_cities": {
        "problem": "atsp",
        "data_file": "atsp_n100_seed3333_out_of_distribution.npz",
    },
    "rcvrptw_new_cities": {
        "problem": "rcvrptw",
        "data_file": "rcvrptw_n100_seed3333_out_of_distribution.npz",
    },
}


def _read_costs(paths: list[Path], key: str = "costs") -> np.ndarray:
    arrays = []
    for path in paths:
        with np.load(path) as payload:
            arrays.append(payload[key])
    return np.concatenate(arrays) if arrays else np.empty(0, dtype=np.float32)


def _write_csv(task_root: Path, group: str) -> Path:
    path = task_root / f"{group}_per_instance_costs.csv"
    rows = []
    for batch_path in sorted((task_root / "raw" / group).glob("batch_*.npz")):
        with np.load(batch_path) as payload:
            costs = payload["costs"]
            indices = payload["instance_indices"]
            routes = payload["routes"]
        for cost, index, route in zip(costs, indices, routes, strict=False):
            rows.append(
                {
                    "group": group,
                    "instance_index": int(index),
                    "cost": f"{float(cost):.6f}",
                    "route_length_saved": int(route.shape[0]),
                }
            )
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def summarize(label: str, ood_root: Path) -> dict[str, Any]:
    task_root = ood_root / label
    g_paths = sorted((task_root / "raw" / "G").glob("batch_*.npz"))
    e1_paths = sorted((task_root / "raw" / "E1").glob("batch_*.npz"))
    if len(g_paths) != 40:
        raise ValueError(f"{label}: expected 40 G batches, got {len(g_paths)}")
    g_all = _read_costs(g_paths)
    e1_costs = _read_costs(e1_paths)
    paired_instances = len(e1_costs)
    if paired_instances == 0:
        raise ValueError(f"{label}: no completed E1 batches")
    g_paired = _read_costs(g_paths)[:paired_instances]
    e1_mean = float(e1_costs.mean())
    g_paired_mean = float(g_paired.mean())
    metadata = TASKS[label]
    summary = {
        "label": label,
        "problem": metadata["problem"],
        "data_file": metadata["data_file"],
        "G": {
            "batches": len(g_paths),
            "mean_cost": float(g_all.mean()),
        },
        "E1": {
            "batches": len(e1_paths),
            "mean_cost": e1_mean,
            "rounds": None,
            "failures": [],
        },
        "paired_instances": paired_instances,
        "G_paired_mean_cost": g_paired_mean,
        "E1_minus_G_percent": (e1_mean / g_paired_mean - 1.0) * 100.0,
        "files": {
            "G_csv": str(_write_csv(task_root, "G").relative_to(ood_root)),
            "E1_csv": str(_write_csv(task_root, "E1").relative_to(ood_root)),
        },
    }
    (task_root / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ood-root", type=Path, required=True)
    parser.add_argument("--task", choices=tuple(TASKS), required=True)
    parser.add_argument("--rounds", type=int, required=True)
    args = parser.parse_args()

    summary = summarize(args.task, args.ood_root)
    summary["E1"]["rounds"] = args.rounds
    results_path = args.ood_root / "ood_results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else {}
    results[args.task] = summary
    results_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
