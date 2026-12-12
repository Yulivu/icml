#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from radar_t03.ood_experiment import OOD_TASKS, run_ood_task
from radar_t03.runtime import seed_everything


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--t03-gates", type=Path, required=True)
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=[label for label, _, _ in OOD_TASKS],
    )
    args = parser.parse_args()

    gates = json.loads(args.t03_gates.read_text())
    rounds_by_problem = {problem: int(item["E1"]["rounds"]) for problem, item in gates["problems"].items()}
    task_lookup = {label: (problem, path) for label, problem, path in OOD_TASKS}
    results_path = args.run_dir / "ood_results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else {}

    seed_everything(0)
    torch.cuda.set_device(args.device_index)
    for label in args.tasks:
        problem, relative_path = task_lookup[label]
        summary = run_ood_task(
            label=label,
            problem=problem,
            data_path=args.data_root / relative_path,
            data_root=args.data_root,
            run_dir=args.run_dir,
            device_index=args.device_index,
            rounds=rounds_by_problem[problem],
        )
        results[label] = summary
        temporary = results_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")
        temporary.replace(results_path)
        print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
