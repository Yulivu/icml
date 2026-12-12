#!/usr/bin/env python3
"""Alternate W and W+SL timing on the same eight ACVRP instances."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from radar_t03.data import load_runtime, problem_specs
from radar_t03.runtime import seed_everything
from radar_t03.t06_search import ParallelLocalSearch, run_els_batch


PHASES = ("sampling", "ls", "ils", "state_construction", "follower_action", "loss_backward")


def validate_routes(result: dict, data: tuple[np.ndarray, np.ndarray, np.ndarray]) -> None:
    demand, capacity, distance = data
    trajectory = np.asarray(result["trajectory"])
    routes = np.asarray(result["routes"])
    if trajectory.shape[0] != 8 or routes.shape[0] != 8 or not np.isfinite(trajectory).all():
        raise ValueError("invalid timing output shape or non-finite trajectory")
    for index, route in enumerate(routes):
        seq = [int(node) for node in route if node >= 0]
        if sorted(node for node in seq if node > 0) != list(range(1, demand.shape[1] + 1)):
            raise ValueError(f"invalid coverage for timing instance {index}")
        load = 0.0
        for node in seq:
            if node == 0:
                load = 0.0
            else:
                load += float(demand[index, node - 1])
                if load > float(capacity[index]) + 1e-5:
                    raise ValueError(f"capacity exceeded for timing instance {index}")
        closed = [0, *seq] + ([] if seq and seq[-1] == 0 else [0])
        cost = sum(float(distance[index, a, b]) for a, b in zip(closed, closed[1:]))
        if abs(cost - float(trajectory[index, -1])) > 1e-4 * max(1.0, abs(cost)):
            raise ValueError(f"route/cost mismatch for timing instance {index}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261210)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    runtime = load_runtime(problem_specs(args.data_root)["rcvrp"], batch_size=8, device=torch.device("cuda:0"))
    with np.load(runtime.spec.data_path, allow_pickle=False) as source:
        data = tuple(source[key][:8].copy() for key in ("demand", "capacity", "distance_matrix"))
    batch = next(iter(runtime.loader))
    if int(batch.batch_size[0]) != 8:
        raise ValueError("expected eight timing instances")
    tds = [runtime.td[i].cpu() for i in range(8)]
    records = []
    for repeat in range(args.repeats):
        for group, mode in (("W", None), ("W+SL", "sl")):
            seed = args.seed + repeat
            seed_everything(seed)
            ls = ParallelLocalSearch(problem="rcvrp", tds=tds, workers=args.workers, seed=seed)
            try:
                torch.cuda.synchronize()
                started = time.perf_counter()
                result = run_els_batch(
                    problem="rcvrp", runtime=runtime, batch=batch, rounds=args.rounds,
                    ls=ls, k=8, ils_iterations=16, start=0, t09_mode=mode,
                    t09_sample_count=16, t09_candidate_count=8,
                    imitation=True, collect_timing=True,
                )
                torch.cuda.synchronize()
                wall = time.perf_counter() - started
            finally:
                ls.close()
            validate_routes(result, data)
            rows = [{key: float(row.get(key, 0.0)) for key in PHASES} for row in result["timings"]]
            records.append({"group": group, "repeat": repeat, "seed": seed, "rounds": rows, "wall_seconds": wall})
            print(json.dumps(records[-1], sort_keys=True), flush=True)
    times = {
        group: [sum(row.values()) for record in records if record["group"] == group for row in record["rounds"]]
        for group in ("W", "W+SL")
    }
    medians = {group: statistics.median(values) for group, values in times.items()}
    ratio = medians["W+SL"] / medians["W"]
    rounds = math.floor(436 / ratio)
    if not math.isfinite(ratio) or ratio <= 0 or rounds < 1:
        raise ValueError("invalid timing ratio")
    payload = {
        "problem": "rcvrp", "instances": 8, "sample_count": 16,
        "candidate_count": 8, "workers": args.workers, "records": records,
        "median_seconds_per_round": medians, "w_sl_over_w": ratio,
        "baseline_rounds": 436, "matched_rounds": rounds,
        "note": "Median phase-sum per round; measured without concurrent RL. Candidate count is unused by SL.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps(payload, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
