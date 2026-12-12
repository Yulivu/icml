#!/usr/bin/env python3
"""Measure T09 single-step bound violations on RADAR test instances."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from radar_t03.data import load_runtime, problem_specs
from radar_t03.t09_common import _clean_for_problem, action_decomposition


def read_routes(root: Path, problem: str) -> np.ndarray:
    arrays = []
    for path in sorted((root / "confirmation" / problem / "W").glob("batch_*.npz")):
        with np.load(path) as payload:
            arrays.append(np.asarray(payload["routes"], dtype=np.int64))
    if not arrays:
        raise FileNotFoundError(root / "confirmation" / problem / "W")
    return np.concatenate(arrays, axis=0)


def read_student(root: Path, route_run: Path, problem: str) -> np.ndarray:
    if problem == "atsp":
        directory = root / "gpu" / "atsp" / "E1_LS"
    else:
        directory = route_run / "confirmation" / problem / "E1-LS"
    arrays = []
    for path in sorted(directory.glob("batch_*.npz")):
        with np.load(path) as payload:
            arrays.append(np.asarray(payload["routes"], dtype=np.int64))
    if not arrays:
        raise FileNotFoundError(directory)
    return np.concatenate(arrays, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--route-run", type=Path, required=True)
    parser.add_argument("--t06-run", type=Path, required=True)
    args = parser.parse_args()
    result: dict[str, object] = {"problems": {}}
    for problem in ("atsp", "rcvrp", "rcvrptw"):
        teacher = read_routes(args.route_run, problem)
        student = read_student(args.t06_run, args.route_run, problem)
        count = min(len(teacher), len(student), 256)
        td = load_runtime(
            problem_specs(args.data_root)[problem],
            batch_size=1,
            device="cpu",
        ).td
        violations = 0
        steps = 0
        values = []
        fallback = 0
        for index in range(count):
            teacher_action = _clean_for_problem(problem, teacher[index])
            student_action = _clean_for_problem(problem, student[index])
            deltas, fallback_count = action_decomposition(
                problem=problem,
                td=td[index],
                student_action=student_action,
                teacher_action=teacher_action,
            )
            fallback += fallback_count
            matrix = td[index]["distance_matrix"].detach().cpu().numpy()
            prefix: list[int] = [0] if problem == "atsp" else []
            for node, delta in zip(student_action, deltas, strict=True):
                node = int(node)
                current = prefix[-1] if prefix else 0
                values.append(float(delta))
                if problem == "atsp":
                    upper = float(matrix[current, node] + matrix[node, current] + 1e-6)
                elif problem == "rcvrp":
                    depot = float(matrix[0].max())
                    upper = float(matrix[current, node] + matrix[node, current] + 6 * depot + 1e-6)
                else:
                    upper = float("inf")
                violations += int(delta > upper)
                prefix.append(node)
                steps += 1
        result["problems"][problem] = {
            "instances": count,
            "steps": steps,
            "bound_violations": violations,
            "bound_violation_rate": violations / max(1, steps),
            "a_mean": float(np.mean(values)),
            "a_positive_rate": float(np.mean(np.asarray(values) > 0)),
            "a_positive_mean": float(np.mean([v for v in values if v > 0])) if any(v > 0 for v in values) else 0.0,
            "tw_fallback_count": fallback,
        }
        print(problem, result["problems"][problem], flush=True)
    output = args.run_dir / "t09_step_bound.json"
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
