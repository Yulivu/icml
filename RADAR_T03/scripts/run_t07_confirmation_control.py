#!/usr/bin/env python3
"""Run matched E1->ILS controls on the T07 confirmation set."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from radar_t03.data import load_runtime, problem_specs
from radar_t03.t06_search import ParallelLocalSearch
from radar_t03.t05 import make_subset_loader

START = 256
COUNT = 256
ITERATIONS = 16


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--t06-run", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    payload = {"group": "E1_ILS_16", "start": START, "instances": COUNT, "problems": {}}
    for problem in ("rcvrp", "rcvrptw"):
        runtime = load_runtime(
            problem_specs(args.data_root)[problem],
            batch_size=128,
            device=torch.device("cpu"),
        )
        loader = make_subset_loader(runtime.td, start=START, count=COUNT, batch_size=128)
        output_root = args.run_dir / "confirmation" / "controls" / problem / "E1_ILS_16"
        costs_all = []
        for batch_index, batch in enumerate(loader):
            index = batch_index
            output = output_root / f"batch_{index:03d}.npz"
            indices = np.arange(
                START + index * 128,
                START + index * 128 + int(batch.batch_size[0]),
                dtype=np.int32,
            )
            if output.exists():
                with np.load(output) as existing:
                    costs_all.append(np.asarray(existing["costs"], dtype=np.float32))
                continue
            source = (
                args.run_dir
                / "confirmation"
                / problem
                / "E1-LS"
                / f"batch_{index:03d}.npz"
            )
            with np.load(source) as existing:
                routes = np.asarray(existing["routes"], dtype=np.int64)
            tds = [
                runtime.td[absolute].cpu()
                for absolute in range(indices[0], indices[0] + len(indices))
            ]
            ls = ParallelLocalSearch(
                problem=problem,
                tds=tds,
                workers=args.workers,
                seed=args.seed + int(indices[0]),
            )
            try:
                result = ls.ils(routes, iterations=ITERATIONS, seed=args.seed)
            finally:
                ls.close()
            output.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                output,
                costs=result.costs.astype(np.float32),
                routes=result.actions.astype(np.int32),
                instance_indices=indices,
            )
            costs_all.append(result.costs.astype(np.float32))
        costs = np.concatenate(costs_all)
        reference = float(
            json.loads((args.t06_run / "confirm_references.json").read_text())[
                "problems"
            ][problem]["mean_cost"]
        )
        payload["problems"][problem] = {
            "instances": int(len(costs)),
            "mean_cost": float(costs.mean()),
            "gap_percent": (float(costs.mean()) / reference - 1.0) * 100.0,
        }
        write_json(args.run_dir / "t07_confirmation_controls.json", payload)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
