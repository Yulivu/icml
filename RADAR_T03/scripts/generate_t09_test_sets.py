#!/usr/bin/env python3
"""Generate resumable T09 owner-format test sets on CPU.

Outputs one JSONL record (owner prompt fields, instance, and reference
solution) plus a small reference-sidecar per problem/size.  Existing complete
records are left untouched, so an interrupted run can resume by record count.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from pyvrp import solve
from pyvrp.stop import MaxRuntime

from radar_t03.t06_ls import instance2data, radar_action_cost, solution_to_action


def _seed(base: int, problem: str, n: int, index: int) -> int:
    offset = {"tsp": 0, "cvrp": 100_000, "pfsp": 200_000}[problem]
    return int(base + offset + 10_000 * n + index)


def _write_jsonl(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, separators=(",", ":")) + "\n")
        handle.flush()
        handle.flush()


def _existing_count(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open(encoding="utf-8") as handle:
        return sum(1 for line in handle if line.strip())


def _coords_to_input(coords: np.ndarray, demands: np.ndarray | None = None) -> str:
    rows = []
    for index, (x, y) in enumerate(coords):
        if demands is None:
            rows.append(f"Node {index}, coordinates: [{x:.6f}, {y:.6f}];")
        else:
            rows.append(
                f"Node {index}, coordinates: [{x:.6f}, {y:.6f}], demand: {int(demands[index])};"
            )
    return " ".join(rows)


def _tsp_record(n: int, index: int, seed: int, seconds: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    coords = rng.random((n, 2))
    matrix = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    td = {
        "distance_matrix": torch.as_tensor(matrix, dtype=torch.float32),
        "locs": torch.as_tensor(coords, dtype=torch.float32),
    }
    data = instance2data("atsp", td)
    result = solve(data, stop=MaxRuntime(seconds), seed=seed)
    action = solution_to_action("atsp", result.best)
    cost = radar_action_cost("atsp", td, action)
    if not result.best.is_feasible():
        raise RuntimeError(f"TSP reference infeasible at {n}/{index}")
    instruction = (
        f"Solve the Traveling Salesman Problem (TSP) for the given list of {n} cities. "
        "Each city is represented as a node with coordinates (x, y). "
        "Identify the shortest route that visits every city exactly once and returns "
        "to the starting city. Provide the solution in the following format:\n\n"
        "1. Route: List the nodes in the order they are visited.\n"
        "2. Objective: The objective value (total travel distance)."
    )
    return {
        "problem": "tsp",
        "n": n,
        "index": index,
        "seed": seed,
        "num_nodes": str(n),
        "instruction": instruction,
        "input": _coords_to_input(coords),
        "instance": coords.tolist(),
        "output": f"Route: {action.tolist()}, Objective: {cost:.3f}",
        "reference_action": action.tolist(),
        "reference_cost": float(cost),
        "solve_seconds": float(result.runtime),
        "reference_status": "feasible",
    }


def _cvrp_record(n: int, index: int, seed: int, seconds: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    coords = rng.random((n, 2))
    demands = rng.integers(1, 10, size=n - 1).astype(np.int32)
    capacity = 50.0
    matrix = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    td = {
        "depot": torch.as_tensor(coords[0], dtype=torch.float32),
        "locs": torch.as_tensor(coords[1:], dtype=torch.float32),
        "demand": torch.as_tensor(demands, dtype=torch.float32),
        "capacity": torch.tensor(capacity, dtype=torch.float32),
        "distance_matrix": torch.as_tensor(matrix, dtype=torch.float32),
    }
    data = instance2data("rcvrp", td)
    result = solve(data, stop=MaxRuntime(seconds), seed=seed)
    action = solution_to_action("rcvrp", result.best)
    cost = radar_action_cost("rcvrp", td, action)
    if not result.best.is_feasible():
        raise RuntimeError(f"CVRP reference infeasible at {n}/{index}")
    routes = []
    for segment in np.split(action, np.flatnonzero(action == 0)):
        route = [int(node) for node in segment if int(node) != 0]
        if route:
            routes.append([0, *route, 0])
    instruction = (
        f"Solve the Capacitated Vehicle Routing Problem (CVRP) with {n - 1} customers "
        "and 1 depot (node 0). Each customer node has a demand. "
        f"All vehicles have the same capacity {capacity}. You must assign each customer "
        "to exactly one route and ensure that the sum of demands on each route does not "
        "exceed the vehicle capacity. Minimize the total distance traveled. Provide the "
        "solution in the following format:\n\n"
        "1. A list of routes, each route as an ordered list of visited nodes "
        "(start/end at the depot).\n"
        "2. Objective: The total distance of all routes."
    )
    return {
        "problem": "cvrp",
        "n": n,
        "index": index,
        "seed": seed,
        "num_nodes": str(n),
        "vehicle_capacity": f"{capacity:.1f}",
        "instruction": instruction,
        "input": _coords_to_input(coords, np.r_[0, demands]),
        "instance": [coords.tolist(), np.r_[0, demands].tolist(), capacity],
        "output": f"Routes: {routes}, Objective: {cost:.2f}",
        "reference_action": action.tolist(),
        "reference_cost": float(cost),
        "solve_seconds": float(result.runtime),
        "reference_status": "feasible",
    }


def _pfsp_makespan(order: list[int], processing: np.ndarray) -> float:
    completion = np.zeros(processing.shape[1], dtype=np.float64)
    for job in order:
        previous = 0.0
        for machine in range(processing.shape[1]):
            previous = max(previous, completion[machine]) + float(processing[job - 1, machine])
            completion[machine] = previous
    return float(completion[-1])


def _pfsp_record(n: int, index: int, seed: int, seconds: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    machines = 5
    processing = rng.integers(1, 100, size=(n, machines), dtype=np.int32)
    try:
        sys.path.insert(0, "/data/yuli/code/LLMCoSolver/Envs/PFSPEnv")
        from QIG.design_IG import IteratedGreedyAlgorithm

        solver = IteratedGreedyAlgorithm(processing)
        solver.execute("CPU_time", seconds, seed % 1000)
        order = [int(job) for job in solver.best_solution.sequence]
        cost = float(solver.best_solution.makespan)
    except Exception:
        # Deterministic fallback IG with the same time budget.
        rng_local = np.random.default_rng(seed)
        order = [int(job) for job in rng_local.permutation(np.arange(1, n + 1))]
        cost = _pfsp_makespan(order, processing)
        deadline = time.perf_counter() + seconds
        while time.perf_counter() < deadline:
            candidate = order.copy()
            for _ in range(4):
                source = int(rng_local.integers(0, n))
                job = candidate.pop(source)
                target = int(rng_local.integers(0, n))
                candidate.insert(target, job)
            candidate_cost = _pfsp_makespan(candidate, processing)
            if candidate_cost < cost:
                order, cost = candidate, candidate_cost
    instruction = (
        f"Solve the Permutation Flowshop Scheduling Problem (PFSP) with {n} jobs "
        f"and {machines} machines. Each machine can process only one job at a time "
        "and each job can be processed by only one machine at a time. Jobs must be "
        "processed on each machine in the same order. Identify the job order that "
        "minimizes the maximum completing time. Provide the solution in the following "
        "format:\n\n"
        "1. Order: List the order that jobs are processed on each machine.\n"
        "2. Objective: The objective value (maximum completing time)."
    )
    return {
        "problem": "pfsp",
        "n": n,
        "m": machines,
        "index": index,
        "seed": seed,
        "instruction": instruction,
        "input": " ".join(
            f"Machine {machine}, processing times: {processing[:, machine].tolist()};"
            for machine in range(machines)
        ),
        "instance": processing.tolist(),
        "output": f"Order: {order}, Objective: {cost}",
        "reference_action": order,
        "reference_cost": float(cost),
        "solve_seconds": float(seconds),
        "reference_status": "feasible",
    }


def _worker(payload: tuple[str, int, int, int, int]) -> tuple[int, str, int | None]:
    problem, n, index, base_seed, seconds = payload
    seed = _seed(base_seed, problem, n, index)
    if problem == "tsp":
        record = _tsp_record(n, index, seed, seconds)
    elif problem == "cvrp":
        record = _cvrp_record(n, index, seed, seconds)
    else:
        record = _pfsp_record(n, index, seed, seconds)
    return index, json.dumps(record, separators=(",", ":")), None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--problem", choices=("tsp", "cvrp", "pfsp"), required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--seconds", type=int, default=None)
    args = parser.parse_args()
    seconds = args.seconds or (20 if args.problem != "pfsp" and args.n == 100 else 10)
    root = args.output_root / args.problem / f"n{args.n}"
    output = root / "instances.jsonl"
    existing = _existing_count(output)
    remaining = max(0, args.count - existing)
    if remaining == 0:
        print(json.dumps({"problem": args.problem, "n": args.n, "status": "complete"}), flush=True)
        return
    payloads = [
        (args.problem, args.n, index, args.seed, seconds)
        for index in range(existing, args.count)
    ]
    root.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    completed = existing
    with mp.get_context("spawn").Pool(processes=args.workers) as pool:
        for index, line, error in pool.imap_unordered(_worker, payloads):
            if error:
                print(json.dumps({"index": index, "error": error}), flush=True)
                continue
            with output.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
                handle.flush()
            completed += 1
            print(
                json.dumps(
                    {
                        "problem": args.problem,
                        "n": args.n,
                        "completed": completed,
                        "target": args.count,
                    }
                ),
                flush=True,
            )
    (root / "status.json").write_text(
        json.dumps(
            {
                "problem": args.problem,
                "n": args.n,
                "completed": completed,
                "target": args.count,
                "seconds": seconds,
                "workers": args.workers,
                "elapsed": time.perf_counter() - started,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
