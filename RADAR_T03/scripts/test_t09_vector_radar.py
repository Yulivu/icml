#!/usr/bin/env python3
"""Validate batched T09 follower/A on actual RADAR instances."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from rl4co.data.utils import load_npz_to_tensordict

from radar_t03.t06_ls import radar_action_cost
from radar_t03.t09_common import Follower
from radar_t03.t09_vector import (
    prepare_teacher,
    stack_instances,
    tsp_step_deltas,
    vrp_step_deltas,
)


def write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--w-root", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--problem", choices=("atsp", "rcvrp", "rcvrptw"))
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    result: dict[str, object] = {"status": "running", "tests": {}}
    specs = {
        "atsp": ("atsp", "atsp_n100_seed3333_in_distribution.npz"),
        "rcvrp": ("rcvrp", "rcvrp_n100_seed3333_in_distribution.npz"),
        "rcvrptw": ("rcvrptw", "rcvrptw_n100_seed3333_in_distribution.npz"),
    }
    if args.problem is not None:
        specs = {args.problem: specs[args.problem]}
    for problem, (folder, filename) in specs.items():
        td = load_npz_to_tensordict(str(args.data_root / "test_data" / folder / filename))
        routes = np.load(args.w_root / problem / "batch_000.npz")["routes"]
        instances = min(125, routes.shape[0])
        tds = [td[index].cpu() for index in range(instances)]
        teachers = routes[:instances]
        num_nodes = int(td[0]["distance_matrix"].shape[0])
        width = 8
        actions = teachers[:, :width].copy()
        actions = torch.as_tensor(actions, dtype=torch.long, device=device)
        candidates = torch.as_tensor(
            rng.integers(0, num_nodes, size=(instances, width, 1)),
            dtype=torch.long,
            device=device,
        )
        teacher, lengths = prepare_teacher(
            np.asarray(teachers, dtype=np.int64),
            problem="atsp" if problem == "atsp" else "rcvrp",
            num_nodes=num_nodes,
            device=device,
        )
        if problem == "atsp":
            instances_td = {
                "distance": torch.stack(
                    [item["distance_matrix"].detach().float() for item in tds],
                    dim=0,
                ).to(device),
                "num_nodes": torch.tensor(num_nodes, dtype=torch.long, device=device),
            }
            vector = tsp_step_deltas(
                distance=instances_td["distance"],
                teacher=teacher,
                teacher_lengths=lengths,
                actions=actions,
                candidates=candidates,
            ).reshape(-1).detach().cpu().numpy()
        else:
            instances_td = stack_instances(tds, device=device)
            vector = vrp_step_deltas(
                instances=instances_td,
                teacher=teacher,
                teacher_lengths=lengths,
                actions=actions,
                candidates=candidates,
                problem=problem,
            ).reshape(-1).detach().cpu().numpy()
        legacy = []
        for index, (instance_td, teacher_row) in enumerate(
            zip(tds, teachers, strict=False)
        ):
            follower = Follower(
                problem="atsp" if problem == "atsp" else problem,
                td=instance_td,
                teacher_action=teacher_row,
            )
            student_row = teachers[index].tolist()
            for step in range(width):
                prefix = student_row[:step]
                candidate = int(candidates[index, step, 0].item())
                legacy.append(
                    follower.value([*prefix, candidate]) - follower.value(prefix)
                )
        errors = np.abs(vector - np.asarray(legacy))
        teacher_scale = np.asarray(
            [
                max(
                    abs(
                        radar_action_cost(
                            "atsp" if problem == "atsp" else problem,
                            td,
                            teacher_row,
                        )
                    ),
                    1e-12,
                )
                for td, teacher_row in zip(tds, teachers, strict=True)
            ]
        )
        relative_errors = errors / np.repeat(teacher_scale, width)
        max_error = float(errors.max())
        max_relative_error = float(relative_errors.max())
        result["tests"][problem] = {
            "instances": instances,
            "pairs": int(errors.size),
            "max_abs_error": max_error,
            "max_relative_error": max_relative_error,
        }
        if max_relative_error >= 1e-6:
            result["status"] = "fail"
        print(problem, result["tests"][problem], flush=True)
    if result["status"] == "running":
        result["status"] = "pass"
    result["pairs_requested"] = args.pairs
    write(args.run_dir / "t09_vector_radar.json", result)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
