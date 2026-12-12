#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from radar_t03.bias_experiment import run_problem, write_cost_csv
from radar_t03.runtime import seed_everything


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--problems", nargs="+", default=["atsp", "rcvrp"])
    args = parser.parse_args()

    seed_everything(0)
    torch.cuda.set_device(args.device_index)
    args.run_dir.mkdir(parents=True, exist_ok=True)
    summaries_path = args.run_dir / "bias_summary.json"
    if summaries_path.exists():
        summaries = json.loads(summaries_path.read_text())
    else:
        summaries = {}

    for problem in args.problems:
        summary = run_problem(
            problem=problem,
            data_root=args.data_root,
            run_dir=args.run_dir,
            device_index=args.device_index,
        )
        summaries[problem] = summary
        temporary = summaries_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(summaries, indent=2, sort_keys=True) + "\n")
        temporary.replace(summaries_path)
        write_cost_csv(args.run_dir, summaries)

    print(json.dumps(summaries, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
