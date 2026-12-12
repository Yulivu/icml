#!/usr/bin/env python3
"""Small T09 lookahead smoke run, safe with multiprocessing spawn."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from radar_t03.data import load_runtime, problem_specs
from radar_t03.t06_search import ParallelLocalSearch, run_els_batch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--problem", choices=("atsp", "rcvrp", "rcvrptw"), default="rcvrp")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--mode", choices=("ro", "sl"), default="ro")
    parser.add_argument("--lookahead-samples", type=int, default=64)
    args = parser.parse_args()
    runtime = load_runtime(
        problem_specs(args.data_root)[args.problem],
        batch_size=args.batch_size,
        device=torch.device("cuda:0"),
    )
    batch = next(iter(runtime.loader))
    tds = [runtime.td[index].cpu() for index in range(int(batch.batch_size[0]))]
    ls = ParallelLocalSearch(
        problem=args.problem,
        tds=tds,
        workers=args.workers,
        seed=0,
    )
    try:
        result = run_els_batch(
            problem=args.problem,
            runtime=runtime,
            batch=batch,
            rounds=args.rounds,
            ls=ls,
            k=1,
            t09_mode=args.mode,
            t09_weight=0.013,
            t09_sample_count=args.lookahead_samples,
        )
        print(
            {
                "trajectory": list(result["trajectory"].shape),
                "routes": list(result["routes"].shape),
                "final_mean": float(result["trajectory"][:, -1].mean()),
            }
        )
    finally:
        ls.close()


if __name__ == "__main__":
    main()
