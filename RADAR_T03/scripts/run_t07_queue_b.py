#!/usr/bin/env python3
"""Run the resumable Queue B E1 streams for T07."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from radar_t03.data import load_runtime, problem_specs
from radar_t03.t05 import _run_e1_subset

ROUNDS = {"rcvrp": 554, "rcvrptw": 377, "atsp": 98}


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--problem", choices=tuple(ROUNDS), required=True)
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=1280)
    args = parser.parse_args()
    runtime = load_runtime(
        problem_specs(args.data_root)[args.problem],
        batch_size=128,
        device=torch.device(f"cuda:{args.device_index}"),
    )
    root = args.run_dir / "queue_b" / args.problem
    if args.start != 0 or args.count != 1280:
        root = root / f"missing_{args.start}_{args.count}"
    result = _run_e1_subset(
        runtime=runtime,
        root=root,
        start=args.start,
        count=args.count,
        rounds=ROUNDS[args.problem],
        seed=args.seed,
        beta=0.0,
    )
    payload = {
        "problem": args.problem,
        "rounds": ROUNDS[args.problem],
        "start": args.start,
        "count": args.count,
        "E1": result,
    }
    suffix = "" if args.start == 0 and args.count == 1280 else f"_{args.start}_{args.count}"
    write_json(args.run_dir / "queue_b" / "status" / f"{args.problem}_E1{suffix}.json", payload)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
