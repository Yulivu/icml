#!/usr/bin/env python3
"""Measure triangle-inequality violations in RADAR test files."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np

MATRIX: np.ndarray | None = None
TRIPLES = 1_000_000


def init(path: str) -> None:
    global MATRIX
    with np.load(path) as payload:
        MATRIX = np.asarray(payload["distance_matrix"], dtype=np.float64)


def measure(index: int) -> tuple[int, int, int, float]:
    assert MATRIX is not None
    matrix = MATRIX[index]
    n = matrix.shape[0]
    rng = np.random.default_rng(20261209 + index)
    violations = 0
    triples = 0
    relative = []
    for _ in range(10):
        idx = rng.integers(0, n, size=(TRIPLES // 10, 3), dtype=np.int32)
        i, j, k = idx[:, 0], idx[:, 1], idx[:, 2]
        direct = matrix[i, k]
        via = matrix[i, j] + matrix[j, k]
        excess = direct - via
        violations += int((excess > 1e-9).sum())
        triples += len(excess)
        relative.append(
            np.maximum(excess, 0.0) / np.maximum(np.abs(via), 1e-12)
        )
    values = np.concatenate(relative)
    return index, triples, violations, float(np.quantile(values, 0.99))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    files = [
        args.data_root / "test_data" / name
        for name in (
            "atsp/atsp_n100_seed3333_in_distribution.npz",
            "atsp/atsp_n100_seed3333_out_of_distribution.npz",
            "rcvrp/rcvrp_n100_seed3333_in_distribution.npz",
            "rcvrp/rcvrp_n100_seed3333_out_of_distribution.npz",
            "rcvrp/rcvrp_n100_seed3333_in_distribution_cluster.npz",
            "rcvrptw/rcvrptw_n100_seed3333_in_distribution.npz",
            "rcvrptw/rcvrptw_n100_seed3333_out_of_distribution.npz",
        )
    ]
    payload: dict[str, object] = {
        "triples_per_instance": TRIPLES,
        "workers": args.workers,
        "files": {},
    }
    ctx = mp.get_context("spawn")
    for path in files:
        with np.load(path) as data:
            instances = int(data["distance_matrix"].shape[0])
        with ctx.Pool(
            processes=args.workers,
            initializer=init,
            initargs=(str(path),),
        ) as pool:
            measurements = list(pool.imap_unordered(measure, range(instances)))
        total_triples = sum(item[1] for item in measurements)
        total_violations = sum(item[2] for item in measurements)
        p99 = np.asarray([item[3] for item in measurements], dtype=np.float64)
        payload["files"][str(path.relative_to(args.data_root))] = {
            "instances": instances,
            "triples": total_triples,
            "triangle_violations": total_violations,
            "triangle_violation_rate": total_violations / max(1, total_triples),
            "relative_excess_p99_instance_median": float(np.median(p99)),
            "relative_excess_p99_instance_max": float(np.max(p99)),
        }
        result_path = args.run_dir / "t09_triangle.json"
        result_path.parent.mkdir(parents=True, exist_ok=True)
        result_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        print(path.name, payload["files"][str(path.relative_to(args.data_root))], flush=True)


if __name__ == "__main__":
    main()
