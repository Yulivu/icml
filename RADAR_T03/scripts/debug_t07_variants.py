#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from radar_t03.data import load_runtime, problem_specs
from radar_t03.runtime import seed_everything
from radar_t03.t06_search import ParallelLocalSearch, run_els_batch
from radar_t03.t07_search import run_els_pool_batch, run_els_rew_batch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=Path("/data/yuli/projects/RADAR_T03/data"))
    parser.add_argument("--problem", choices=("rcvrp", "rcvrptw"), default="rcvrp")
    parser.add_argument("--variant", choices=("A-pool", "A-rew", "A-ils4", "A-ils16"), default="A-pool")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    runtime = load_runtime(
        problem_specs(args.data_root)[args.problem],
        batch_size=args.batch_size,
        device=torch.device(args.device),
    )
    batch = next(iter(runtime.loader))
    tds = [runtime.td[index].cpu() for index in range(int(batch.batch_size[0]))]
    ls = ParallelLocalSearch(problem=args.problem, tds=tds, workers=args.workers, seed=args.seed)
    try:
        seed_everything(args.seed)
        if args.variant == "A-pool":
            result = run_els_pool_batch(
                problem=args.problem,
                runtime=runtime,
                batch=batch,
                rounds=args.rounds,
                ls=ls,
                base_lambda=0.013,
                base_k=8,
            )
        elif args.variant == "A-rew":
            result = run_els_rew_batch(
                problem=args.problem,
                runtime=runtime,
                batch=batch,
                rounds=args.rounds,
                ls=ls,
                base_lambda=0.013,
            )
        else:
            result = run_els_batch(
                problem=args.problem,
                runtime=runtime,
                batch=batch,
                rounds=args.rounds,
                ls=ls,
                k=8,
                ils_iterations=4 if args.variant == "A-ils4" else 16,
            )
        trajectory = np.asarray(result["trajectory"])
        print(
            json.dumps(
                {
                    "variant": args.variant,
                    "problem": args.problem,
                    "batch_size": int(batch.batch_size[0]),
                    "trajectory_shape": list(trajectory.shape),
                    "routes_shape": list(np.asarray(result["routes"]).shape),
                    "final_mean_cost": float(trajectory[:, -1].mean()),
                    "finite": bool(np.isfinite(trajectory).all()),
                },
                indent=2,
            )
        )
    finally:
        ls.close()


if __name__ == "__main__":
    main()
