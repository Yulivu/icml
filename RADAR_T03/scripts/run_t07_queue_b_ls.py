#!/usr/bin/env python3
"""Run resumable G+LS and E1->LS for a Queue B test set."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from radar_t03.data import load_runtime, problem_specs
from radar_t03.runtime import seed_everything
from radar_t03.t06_ls import generate_g_routes
from run_t06 import local_search_group

COUNT = 1280
BATCH_SIZE = 32


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def complete(output: Path) -> bool:
    return (output / "routes.npz").exists() and (output / "costs.csv").exists()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--problem", choices=("rcvrp", "rcvrptw", "atsp"), required=True)
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    spec = problem_specs(args.data_root)[args.problem]
    runtime = load_runtime(
        spec,
        batch_size=BATCH_SIZE,
        device=torch.device(f"cuda:{args.device_index}"),
    )
    root = args.run_dir / "queue_b" / args.problem
    status: dict[str, object] = {"problem": args.problem, "instances": COUNT, "groups": {}}

    g_output = root / "G_LS"
    if not complete(g_output):
        seed_everything(args.seed)
        costs, routes = generate_g_routes(
            runtime=runtime,
            start=0,
            count=COUNT,
            batch_size=BATCH_SIZE,
        )
        status["groups"]["G"] = local_search_group(
            problem=args.problem,
            td=runtime.td,
            routes=routes,
            costs=costs,
            output=g_output,
            reference=spec.reference_cost,
            seed=args.seed,
        )
        write_json(root / "G_LS" / "status.json", status["groups"]["G"])
    else:
        status["groups"]["G"] = {"status": "already_complete"}

    e1_output = root / "E1_LS"
    if not complete(e1_output):
        paths = sorted((root / "E1").glob("batch_*.npz"))
        if len(paths) != 10:
            raise RuntimeError(f"E1 is incomplete: {len(paths)}/10 batches")
        routes = []
        costs = []
        for path in paths:
            with np.load(path) as payload:
                routes.append(np.asarray(payload["routes"], dtype=np.int64))
                costs.append(np.asarray(payload["costs"], dtype=np.float32))
        status["groups"]["E1"] = local_search_group(
            problem=args.problem,
            td=runtime.td,
            routes=np.concatenate(routes, axis=0),
            costs=np.concatenate(costs, axis=0),
            output=e1_output,
            reference=spec.reference_cost,
            seed=args.seed,
        )
        write_json(root / "E1_LS" / "status.json", status["groups"]["E1"])
    else:
        status["groups"]["E1"] = {"status": "already_complete"}

    write_json(root / "status.json", status)
    print(json.dumps(status, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
