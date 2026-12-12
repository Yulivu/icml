#!/usr/bin/env python3
"""Measure reduced-cost negativity before clipping for T04."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from radar_t03.bias import hungarian_duals


def measure(distances: np.ndarray) -> dict[str, float | int]:
    negative_total = 0
    negative_diagonal = 0
    negative_off_diagonal = 0
    max_negative = 0.0
    scale = max(1.0, float(np.max(np.abs(distances))))
    tolerance = 1e-7 * scale
    for matrix in distances:
        row_dual, col_dual = hungarian_duals(matrix)
        raw = np.asarray(matrix, dtype=np.float64) - row_dual[:, None] - col_dual[None, :]
        negative = raw < -tolerance
        diagonal = np.eye(raw.shape[0], dtype=bool)
        negative_total += int(negative.sum())
        negative_diagonal += int((negative & diagonal).sum())
        negative_off_diagonal += int((negative & ~diagonal).sum())
        if negative.any():
            max_negative = max(max_negative, float((-raw[negative]).max()))
    return {
        "instances": int(distances.shape[0]),
        "negative_edges_before_clip": negative_total,
        "negative_diagonal_edges": negative_diagonal,
        "negative_off_diagonal_edges": negative_off_diagonal,
        "max_negative_before_clip": max_negative,
        "tolerance": tolerance,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    paths = {
        "atsp": args.data_root / "test_data" / "atsp" / "atsp_n100_seed3333_in_distribution.npz",
        "rcvrp": args.data_root / "test_data" / "rcvrp" / "rcvrp_n100_seed3333_in_distribution.npz",
    }
    output = {}
    for problem, path in paths.items():
        with np.load(path) as payload:
            output[problem] = measure(payload["distance_matrix"])
        print(problem, json.dumps(output[problem], sort_keys=True), flush=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
