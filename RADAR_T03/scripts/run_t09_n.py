#!/usr/bin/env python3
"""Run one resumable T09 neural-queue group."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from radar_t03.data import load_runtime, problem_specs
from radar_t03.runtime import seed_everything
from radar_t03.t06_search import ParallelLocalSearch, run_els_batch
from radar_t03.t05 import make_subset_loader

ROUNDS = {"atsp": 98, "rcvrp": 436, "rcvrptw": 230}
GROUPS = {"W", "W+RO", "W+SL", "RO-seq", "RO-unw"}


def write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--problem", choices=tuple(ROUNDS), required=True)
    parser.add_argument("--group", choices=tuple(GROUPS), required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sample-count", type=int, default=64)
    parser.add_argument("--candidate-count", type=int, choices=(8, 16), default=16)
    parser.add_argument("--rounds", type=int, default=None)
    args = parser.parse_args()
    runtime = load_runtime(
        problem_specs(args.data_root)[args.problem],
        batch_size=args.batch_size,
        device=torch.device("cuda:0"),
    )
    root = args.run_dir / "n" / args.group / args.problem
    status = {
        "problem": args.problem,
        "group": args.group,
        "rounds": args.rounds if args.rounds is not None else ROUNDS[args.problem],
        "start": args.start,
        "count": args.count,
        "batch_size": args.batch_size,
        "workers": args.workers,
        "sample_count": args.sample_count,
        "candidate_count": args.candidate_count,
        "seed": args.seed,
    }
    batches = list(
        make_subset_loader(
            runtime.td,
            start=args.start,
            count=args.count,
            batch_size=args.batch_size,
        )
    )
    for batch_index, batch in enumerate(batches):
        batch_start = args.start + batch_index * args.batch_size
        path = root / f"batch_{batch_index:03d}.npz"
        if path.exists():
            continue
        tds = [
            runtime.td[batch_start + index].cpu()
            for index in range(int(batch.batch_size[0]))
        ]
        ls = ParallelLocalSearch(
            problem=args.problem,
            tds=tds,
            workers=args.workers,
            seed=args.seed + batch_start,
        )
        try:
            seed_everything(args.seed + batch_start)
            if args.group == "W":
                mode = None
                imitation = True
            elif args.group == "W+RO":
                mode = "ro"
                imitation = True
            elif args.group == "W+SL":
                mode = "sl"
                imitation = True
            elif args.group == "RO-seq":
                mode = "ro"
                imitation = False
            else:
                mode = "ro"
                imitation = True
            result = run_els_batch(
                problem=args.problem,
                runtime=runtime,
                batch=batch,
                rounds=args.rounds if args.rounds is not None else ROUNDS[args.problem],
                ls=ls,
                k=8,
                ils_iterations=16,
                start=batch_start,
                t09_mode=mode,
                t09_sample_count=args.sample_count,
                t09_candidate_count=args.candidate_count,
                imitation=imitation,
            )
        finally:
            ls.close()
        indices = np.arange(
            batch_start,
            batch_start + int(batch.batch_size[0]),
            dtype=np.int32,
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            trajectory=np.asarray(result["trajectory"], dtype=np.float32),
            costs=np.asarray(result["trajectory"][:, -1], dtype=np.float32),
            routes=np.asarray(result["routes"], dtype=np.int32),
            instance_indices=indices,
        )
        status.setdefault("completed_batches", []).append(batch_index)
        write(root / "status.json", status)
        print(f"{args.group} {args.problem} batch {batch_index + 1} complete", flush=True)
    write(root / "status.json", status)
    print(json.dumps(status, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
