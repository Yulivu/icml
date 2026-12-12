#!/usr/bin/env python3
"""Compare the batched T09 follower/A path with the legacy implementation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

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


def tsp_td(rng: np.random.Generator, n: int) -> dict[str, torch.Tensor]:
    locs = rng.random((n, 2))
    matrix = np.linalg.norm(locs[:, None, :] - locs[None, :, :], axis=-1)
    return {"distance_matrix": torch.as_tensor(matrix, dtype=torch.float32)}


def cvrp_td(rng: np.random.Generator, n: int) -> dict[str, torch.Tensor]:
    locs = rng.random((n, 2))
    matrix = np.linalg.norm(locs[:, None, :] - locs[None, :, :], axis=-1)
    demand = rng.integers(1, 4, size=n)
    demand[0] = 0
    capacity = int(demand.sum() // 3 + demand.max())
    return {
        "distance_matrix": torch.as_tensor(matrix, dtype=torch.float32),
        "demand": torch.as_tensor(demand / capacity, dtype=torch.float32),
        "capacity": torch.tensor(1.0),
    }


def teacher_and_student(
    rng: np.random.Generator,
    *,
    problem: str,
    n: int,
) -> tuple[list[int], list[int]]:
    if problem == "atsp":
        teacher = [0, *rng.permutation(np.arange(1, n)).tolist()]
        student = [0, *rng.permutation(np.arange(1, n)).tolist()]
        return teacher, student
    customers = list(range(1, n))
    routes = [customers[i::3] for i in range(3)]
    teacher: list[int] = []
    for index, route in enumerate(routes):
        if index:
            teacher.append(0)
        teacher.extend(route)
    student: list[int] = []
    for index, route in enumerate(routes):
        if index:
            student.append(0)
        student.extend(list(reversed(route)))
    return teacher, student


def pad_rows(rows: list[list[int]], *, fill: int) -> torch.Tensor:
    width = max(len(row) for row in rows)
    result = torch.full((len(rows), width), fill, dtype=torch.long)
    for index, row in enumerate(rows):
        result[index, : len(row)] = torch.tensor(row, dtype=torch.long)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261209)
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    result: dict[str, object] = {"status": "running", "tests": {}}
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    n = 8
    instances = 125
    tds = [tsp_td(rng, n) for _ in range(instances)]
    teachers = []
    students = []
    for _ in range(instances):
        teacher, student = teacher_and_student(rng, problem="atsp", n=n)
        teachers.append(teacher)
        students.append(student)
    teacher = pad_rows(teachers, fill=-1).to(device)
    teacher, lengths = prepare_teacher(
        teacher,
        problem="atsp",
        num_nodes=n,
        device=device,
    )
    actions = pad_rows(students, fill=-1).to(device)
    steps = actions.shape[1]
    candidates = torch.as_tensor(
        rng.integers(0, n, size=(instances, steps, 1)),
        dtype=torch.long,
        device=device,
    )
    distance = torch.stack([td["distance_matrix"] for td in tds], dim=0).to(device)
    tsp_teacher = teacher
    tsp_actions = actions
    vector = tsp_step_deltas(
        distance=distance,
        teacher=teacher,
        teacher_lengths=lengths,
        actions=actions,
        candidates=candidates,
    )
    legacy = []
    for index, (td, teacher_row, student_row) in enumerate(zip(tds, teachers, students, strict=True)):
        follower = Follower(problem="atsp", td=td, teacher_action=teacher_row)
        for step in range(steps):
            prefix = student_row[:step]
            candidate = int(candidates[index, step, 0].item())
            legacy.append(follower.value([*prefix, candidate]) - follower.value(prefix))
    errors = np.abs(vector.reshape(-1).detach().cpu().numpy() - np.asarray(legacy))
    teacher_scale = np.asarray(
        [max(abs(radar_action_cost("atsp", td, np.asarray(row))), 1e-12) for td, row in zip(tds, teachers, strict=True)]
    )
    relative_errors = errors / np.repeat(teacher_scale, steps)
    result["tests"]["tsp"] = {
        "pairs": int(errors.size),
        "max_abs_error": float(errors.max()),
        "max_relative_error": float(relative_errors.max()),
    }
    if relative_errors.max() > 1e-6:
        result["status"] = "fail"
    student_candidates = tsp_actions.unsqueeze(-1)
    student_deltas = tsp_step_deltas(
        distance=distance,
        teacher=tsp_teacher,
        teacher_lengths=lengths,
        actions=tsp_actions,
        candidates=student_candidates,
    ).sum(dim=1)
    tsp_identity_errors = []
    for index, (td, teacher_row, student_row) in enumerate(zip(tds, teachers, students, strict=True)):
        expected = radar_action_cost("atsp", td, np.asarray(student_row)) - radar_action_cost(
            "atsp", td, np.asarray(teacher_row)
        )
        tsp_identity_errors.append(
            abs(float(student_deltas[index].item()) - expected)
        )
    tsp_identity_relative = [
        error / max(abs(radar_action_cost("atsp", td, np.asarray(student_row))), 1e-12)
        for error, (td, student_row) in zip(tsp_identity_errors, zip(tds, students, strict=True), strict=True)
    ]
    result["tests"]["ut1_tsp"] = {
        "max_abs_error": float(max(tsp_identity_errors)),
        "max_relative_error": float(max(tsp_identity_relative)),
    }
    if max(tsp_identity_relative) > 1e-6:
        result["status"] = "fail"

    tds = [cvrp_td(rng, n) for _ in range(instances)]
    teachers = []
    students = []
    for _ in range(instances):
        teacher, student = teacher_and_student(rng, problem="rcvrp", n=n)
        teachers.append(teacher)
        students.append(student)
    teacher = pad_rows(teachers, fill=-1).to(device)
    teacher, lengths = prepare_teacher(
        teacher,
        problem="rcvrp",
        num_nodes=n,
        device=device,
    )
    actions = pad_rows(students, fill=-1).to(device)
    steps = actions.shape[1]
    candidates = torch.as_tensor(
        rng.integers(0, n, size=(instances, steps, 1)),
        dtype=torch.long,
        device=device,
    )
    instances_td = stack_instances(tds, device=device)
    cvrp_teacher = teacher
    cvrp_actions = actions
    vector = vrp_step_deltas(
        instances=instances_td,
        teacher=teacher,
        teacher_lengths=lengths,
        actions=actions,
        candidates=candidates,
        problem="rcvrp",
    )
    legacy = []
    for index, (td, teacher_row, student_row) in enumerate(zip(tds, teachers, students, strict=True)):
        follower = Follower(problem="rcvrp", td=td, teacher_action=teacher_row)
        for step in range(steps):
            prefix = student_row[:step]
            candidate = int(candidates[index, step, 0].item())
            legacy.append(follower.value([*prefix, candidate]) - follower.value(prefix))
    errors = np.abs(vector.reshape(-1).detach().cpu().numpy() - np.asarray(legacy))
    teacher_scale = np.asarray(
        [max(abs(radar_action_cost("rcvrp", td, np.asarray(row))), 1e-12) for td, row in zip(tds, teachers, strict=True)]
    )
    relative_errors = errors / np.repeat(teacher_scale, steps)
    result["tests"]["cvrp"] = {
        "pairs": int(errors.size),
        "max_abs_error": float(errors.max()),
        "max_relative_error": float(relative_errors.max()),
    }
    if relative_errors.max() > 1e-6:
        result["status"] = "fail"
    student_deltas = vrp_step_deltas(
        instances=instances_td,
        teacher=cvrp_teacher,
        teacher_lengths=lengths,
        actions=cvrp_actions,
        candidates=cvrp_actions.unsqueeze(-1),
        problem="rcvrp",
    ).sum(dim=1)
    cvrp_identity_errors = []
    for index, (td, teacher_row, student_row) in enumerate(zip(tds, teachers, students, strict=True)):
        expected = radar_action_cost("rcvrp", td, np.asarray(student_row)) - radar_action_cost(
            "rcvrp", td, np.asarray(teacher_row)
        )
        cvrp_identity_errors.append(
            abs(float(student_deltas[index].item()) - expected)
        )
    cvrp_identity_relative = [
        error / max(abs(radar_action_cost("rcvrp", td, np.asarray(student_row))), 1e-12)
        for error, (td, student_row) in zip(cvrp_identity_errors, zip(tds, students, strict=True), strict=True)
    ]
    result["tests"]["ut1_cvrp"] = {
        "max_abs_error": float(max(cvrp_identity_errors)),
        "max_relative_error": float(max(cvrp_identity_relative)),
    }
    if max(cvrp_identity_relative) > 1e-6:
        result["status"] = "fail"
    result["status"] = "pass" if result["status"] == "running" else result["status"]
    result["pairs_requested"] = args.pairs
    write(args.run_dir / "t09_vector_compare.json", result)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
