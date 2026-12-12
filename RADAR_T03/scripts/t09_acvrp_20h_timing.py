#!/usr/bin/env python3
"""Alternate ACVRP W and two-route W+RO on the same eight instances."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from radar_t03.data import load_runtime, problem_specs
from radar_t03.runtime import seed_everything
from radar_t03.t06_search import ParallelLocalSearch, run_els_batch


PHASES = ("sampling", "ls", "ils", "state_construction", "follower_action", "loss_backward")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261210)
    parser.add_argument("--candidate-count", type=int, choices=(8, 16), default=16)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    runtime = load_runtime(problem_specs(args.data_root)["rcvrp"], batch_size=8, device=torch.device("cuda:0"))
    batch = next(iter(runtime.loader))
    if int(batch.batch_size[0]) != 8:
        raise ValueError("expected eight timing instances")
    tds = [runtime.td[i].cpu() for i in range(8)]
    records = []
    for repeat in range(args.repeats):
        for group, mode in (("W", None), ("W+RO", "ro")):
            seed = args.seed + repeat
            seed_everything(seed)
            ls = ParallelLocalSearch(problem="rcvrp", tds=tds, workers=args.workers, seed=seed)
            try:
                torch.cuda.synchronize()
                started = time.perf_counter()
                result = run_els_batch(
                    problem="rcvrp", runtime=runtime, batch=batch, rounds=args.rounds,
                    ls=ls, k=8, ils_iterations=16, start=0, t09_mode=mode,
                    t09_sample_count=16, imitation=True, collect_timing=True,
                    t09_candidate_count=args.candidate_count,
                )
                torch.cuda.synchronize()
                wall = time.perf_counter() - started
            finally:
                ls.close()
            if not np.isfinite(result["trajectory"]).all():
                raise FloatingPointError(f"non-finite {group} trajectory")
            rounds = [
                {key: float(row.get(key, 0.0)) for key in PHASES}
                for row in result["timings"]
            ]
            records.append({"group": group, "repeat": repeat, "seed": seed,
                            "rounds": rounds, "wall_seconds": wall})
            print(json.dumps(records[-1], sort_keys=True), flush=True)
    group_times = {}
    for group in ("W", "W+RO"):
        group_times[group] = float(np.mean([
            sum(sum(row.values()) for row in record["rounds"]) / len(record["rounds"])
            for record in records if record["group"] == group
        ]))
    payload = {"problem": "rcvrp", "instances": 8, "sample_count": 16,
               "candidate_count": args.candidate_count, "workers": args.workers, "records": records,
               "seconds_per_round": group_times,
               "w_ro_over_w": group_times["W+RO"] / group_times["W"]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    print(json.dumps(payload, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
