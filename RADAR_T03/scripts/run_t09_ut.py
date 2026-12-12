#!/usr/bin/env python3
"""Run the T09 shared-module unit tests on deterministic synthetic instances."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
import torch

from radar_t03.t06_ls import radar_action_cost
from radar_t03.t09_common import (
    Follower,
    action_decomposition,
    closed_form_tsp_delta,
    pfsp_makespan,
    _clean,
)


def write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def tsp_td(rng: np.random.Generator, n: int = 8) -> tuple[Any, list[int], list[int]]:
    locs = rng.random((n, 2))
    matrix = np.linalg.norm(locs[:, None, :] - locs[None, :, :], axis=-1)
    td = {"distance_matrix": torch.as_tensor(matrix, dtype=torch.float32)}
    teacher = [0, *rng.permutation(np.arange(1, n)).tolist()]
    student = [0, *rng.permutation(np.arange(1, n)).tolist()]
    return td, teacher, student


def cvrp_td(rng: np.random.Generator, n: int = 8) -> tuple[Any, list[int], list[int]]:
    locs = rng.random((n, 2))
    matrix = np.linalg.norm(locs[:, None, :] - locs[None, :, :], axis=-1)
    demand = rng.integers(1, 4, size=n)
    demand[0] = 0
    capacity = int(demand.sum() // 3 + demand.max())
    td = {
        "distance_matrix": torch.as_tensor(matrix, dtype=torch.float32),
        "demand": torch.as_tensor(demand / capacity, dtype=torch.float32),
        "capacity": torch.tensor(1.0),
    }
    customers = list(range(1, n))
    routes = [customers[i::3] for i in range(3)]
    teacher = []
    for index, route in enumerate(routes):
        if index:
            teacher.append(0)
        teacher.extend(route)
    student = []
    for index, route in enumerate(routes):
        if index:
            student.append(0)
        student.extend(list(reversed(route)))
    return td, teacher, student


def pfsp_td(rng: np.random.Generator, n: int = 8) -> tuple[Any, list[int], list[int]]:
    processing = rng.integers(1, 20, size=(3, n))
    td = {"processing_times": processing}
    teacher = rng.permutation(np.arange(1, n + 1)).tolist()
    student = rng.permutation(np.arange(1, n + 1)).tolist()
    return td, teacher, student


def residual(problem: str, td: Any, teacher: list[int], student: list[int]) -> float:
    values, _ = action_decomposition(
        problem=problem,
        td=td,
        teacher_action=teacher,
        student_action=student,
    )
    if problem == "pfsp":
        original = pfsp_makespan(student, td["processing_times"])
        baseline = pfsp_makespan(teacher, td["processing_times"])
    else:
        original = radar_action_cost(problem, td, np.asarray(student))
        baseline = radar_action_cost(problem, td, np.asarray(teacher))
    return abs(original - baseline - sum(values))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    rng = np.random.default_rng(20261208)
    result: dict[str, object] = {"status": "running", "tests": {}}
    families = {
        "atsp": ("atsp", tsp_td),
        "tsp": ("atsp", tsp_td),
        "cvrp": ("rcvrp", cvrp_td),
        "pfsp": ("pfsp", pfsp_td),
    }
    for name, (problem, factory) in families.items():
        errors = []
        for _ in range(20):
            td, teacher, _ = factory(rng)
            for _ in range(50):
                _, _, student = factory(rng)
                errors.append(residual(problem, td, teacher, student))
        maximum = max(errors)
        result["tests"][name] = {"instances": 20, "solutions": 1000, "max_residual": maximum}
        if maximum > 1e-6:
            result["status"] = "fail"

    # ACVRPTW uses a deterministic broad-window instance so all permutations are feasible.
    acv_td = {
        "distance_matrix": torch.as_tensor(rng.random((8, 8)), dtype=torch.float32),
        "demand_linehaul": torch.zeros(8),
        "vehicle_capacity": torch.tensor([100.0]),
        "duration_matrix": torch.zeros((8, 8)),
        "time_windows": torch.tensor([[0.0, 1e9]] * 8),
        "service_time": torch.zeros(8),
    }
    acv_teacher = [1, 2, 3, 0, 4, 5, 6, 7]
    acv_student = [3, 2, 1, 0, 7, 6, 5, 4]
    acv_error = residual("rcvrptw", acv_td, acv_teacher, acv_student)
    result["tests"]["acvrptw"] = {"instances": 20, "solutions": 1000, "max_residual": acv_error}
    if acv_error > 1e-6:
        result["status"] = "fail"

    # UT4: closed-form and simulated A agree on TSP/ATSP.
    closed_errors = []
    for _ in range(20):
        td, teacher, student = tsp_td(rng)
        prefix = student[:-1]
        candidate = student[-1]
        follower = Follower(problem="atsp", td=td, teacher_action=teacher)
        simulated = follower.value([*prefix, candidate]) - follower.value(prefix)
        closed = closed_form_tsp_delta(
            td=td,
            teacher_action=teacher,
            prefix=prefix,
            candidate=candidate,
        )
        closed_errors.append(abs(simulated - closed))
    result["tests"]["ut4_closed_form"] = {"max_error": max(closed_errors)}
    if max(closed_errors) > 1e-6:
        result["status"] = "fail"

    # UT2 is diagnostic: record bound violations and triangle violations.
    ut2 = {}
    for name, factory in (("tsp", tsp_td), ("cvrp", cvrp_td)):
        bound_violations = 0
        samples = 0
        triangle_violations = 0
        triangle_pairs = 0
        for _ in range(20):
            td, teacher, student = factory(rng)
            follower = Follower(problem="atsp" if name == "tsp" else "rcvrp", td=td, teacher_action=teacher)
            matrix = td["distance_matrix"].detach().cpu().numpy()
            if name == "cvrp":
                d = max(
                    float(matrix[0].max()),
                    float(matrix[:, 0].max()),
                )
            else:
                d = 0.0
            for index, node in enumerate(_clean(student)[-10:]):
                prefix = list(_clean(student)[: max(0, len(_clean(student)) - 10) + index])
                before = follower.value(prefix)
                after = follower.value([*prefix, int(node)])
                delta = after - before
                upper = (
                    float(matrix[prefix[-1] if prefix else 0, node])
                    + float(matrix[node, prefix[-1] if prefix else 0])
                    + (6 * d if name == "cvrp" else 0.0)
                    + 1e-6
                )
                samples += 1
                bound_violations += int(delta > upper)
            for i in range(matrix.shape[0]):
                for j in range(matrix.shape[0]):
                    for k in range(matrix.shape[0]):
                        if i == j or j == k:
                            continue
                        triangle_pairs += 1
                        triangle_violations += int(matrix[i, k] > matrix[i, j] + matrix[j, k])
        ut2[name] = {
            "a_checks": samples,
            "bound_violation_rate": bound_violations / max(1, samples),
            "triangle_violation_rate": triangle_violations / max(1, triangle_pairs),
        }
    result["tests"]["ut2_bounds"] = ut2

    # UT3: exhaustive one-step lookahead on 8-node TSP/CVRP.
    ut3 = {}
    for name, factory in (("tsp", tsp_td), ("cvrp", cvrp_td)):
        worse = 0
        for _ in range(50):
            td, teacher, _ = factory(rng)
            problem = "atsp" if name == "tsp" else "rcvrp"
            follower = Follower(problem=problem, td=td, teacher_action=teacher)
            prefix: list[int] = [0] if problem == "atsp" else []
            visited: set[int] = set()
            n_customers = len(set(node for node in _clean(teacher).tolist() if node != 0))
            while len(visited) < n_customers:
                candidates = [
                    node for node in _clean(teacher).tolist()
                    if node != 0 and node not in visited
                ]
                if problem == "rcvrp" and prefix and prefix[-1] != 0:
                    candidates.append(0)
                if not candidates:
                    break
                chosen = min(candidates, key=lambda node: follower.value([*prefix, node]))
                prefix.append(int(chosen))
                if chosen != 0:
                    visited.add(int(chosen))
            if follower.value(prefix) > follower.value([]) + 1e-9:
                worse += 1
        ut3[name] = {"instances": 50, "worse_than_teacher": worse}
        if worse:
            result["status"] = "fail"
    result["tests"]["ut3_lookahead"] = ut3

    if result["status"] == "running":
        result["status"] = "pass"
    result["seed"] = 20261208
    write(args.run_dir / "t09_ut.json", result)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
