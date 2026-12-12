#!/usr/bin/env python3
"""Normalize generated T09 records to the owner prompt format."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np


def _nearest(coords: np.ndarray, count: int = 2) -> list[list[tuple[int, float]]]:
    matrix = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    np.fill_diagonal(matrix, np.inf)
    indices = np.argsort(matrix, axis=1)[:, :count]
    return [
        [(int(index), float(matrix[row, index])) for index in indices[row]]
        for row in range(coords.shape[0])
    ]


def _tsp(record: dict, coords: np.ndarray) -> dict:
    neighbors = _nearest(coords)
    rows = []
    for index, (x, y) in enumerate(coords.tolist()):
        neighbor_text = [f"{node}: {distance:.1f}" for node, distance in neighbors[index]]
        rows.append(
            f"Node {index}, coordinates: [{x}, {y}], neighbors: {neighbor_text};"
        )
    n = coords.shape[0]
    instruction = (
        f"Solve the Traveling Salesman Problem (TSP) for the given list of {n} cities. "
        "Each city is represented as a node with coordinates (x, y). "
        "Identify the shortest route that visits every city exactly once and returns "
        f"to the starting city. The input includes city coordinates, the 2 nearest "
        "neighbors for each city, and their respective distances. "
        "Provide the solution in the following format:\n\n"
        "1. Route: List the nodes in the order they are visited.\n"
        "2. Objective: The objective value (total travel distance)."
    )
    output = record["output"]
    match = re.search(r"Route:\s*\[([^\]]+)\]", output)
    if match:
        values = [int(value.strip()) for value in match.group(1).split(",")]
        if values and values[0] != values[-1]:
            values.append(values[0])
            objective = output.split("Objective:", 1)[-1].strip()
            output = f"Route: {values}, Objective: {objective}"
    record["instruction"] = instruction
    record["input"] = ".".join("".join(rows).rsplit(";", 1))
    record["output"] = output
    return record


def _cvrp(record: dict, instance: list) -> dict:
    coords = np.asarray(instance[0], dtype=np.float64)
    demands = np.asarray(instance[1], dtype=np.int64)
    capacity = float(instance[2])
    neighbors = _nearest(coords)
    rows = []
    for index, (x, y) in enumerate(coords.tolist()):
        neighbor_text = [f"{node}: {distance:.1f}" for node, distance in neighbors[index]]
        rows.append(
            f"Node {index}, coordinates: [{x}, {y}], demand: {int(demands[index])}, "
            f"neighbors: {neighbor_text};"
        )
    instruction = (
        f"Solve the Capacitated Vehicle Routing Problem (CVRP) with {coords.shape[0] - 1} "
        "customers and 1 depot (node 0). Each customer node has a demand. "
        f"All vehicles have the same capacity {capacity}. You must assign each customer "
        "to exactly one route and ensure that the sum of demands on each route does not "
        "exceed the vehicle capacity. Minimize the total distance traveled. The input "
        "includes city coordinates, demands, the 2 nearest neighbors for each city, and "
        "their respective distances. Provide the solution in the following format:\n\n"
        "1. A list of routes, each route as an ordered list of visited nodes "
        "(start/end at the depot).\n"
        "2. Objective: The total distance of all routes."
    )
    record["instruction"] = instruction
    record["input"] = ".".join("".join(rows).rsplit(";", 1))
    return record


def _pfsp(record: dict, processing: np.ndarray) -> dict:
    n_jobs, machines = processing.shape
    machine_rows = []
    for machine in range(machines):
        order = np.argsort(processing[:, machine])[:2]
        lowest = [
            f"{int(job)}: {processing[job, machine]}" for job in order
        ]
        machine_rows.append(
            f"Machine {machine}, processing times: {processing[:, machine].tolist()}, "
            f"jobs with lowest processing time: {lowest};"
        )
    instruction = (
        f"Solve the Permutation Flowshop Scheduling Problem (PFSP) with {n_jobs} jobs "
        f"and {machines} machines. Each machine can process only one job at a time and "
        "each job can be processed by only one machine at a time. Jobs must be processed "
        "on each machine in the same order. Identify the job order that minimizes the "
        "maximum completing time. The input includes the processing times of each machine "
        "on every job, the jobs with lowest processing time for each machine, and their "
        "respective processing times. Provide the solution in the following format:\n\n"
        "1. Order: List the order that jobs are processed on each machine.\n"
        "2. Objective: The objective value (maximum completing time)."
    )
    record["instruction"] = instruction
    record["input"] = ".".join("".join(machine_rows).rsplit(";", 1))
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--problem", choices=("tsp", "cvrp", "pfsp"), required=True)
    parser.add_argument("--n", type=int, required=True)
    args = parser.parse_args()
    directory = args.root / args.problem / f"n{args.n}"
    source = directory / "instances.jsonl"
    records = [
        json.loads(line)
        for line in source.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    normalized = []
    for record in records:
        if args.problem == "tsp":
            record = _tsp(record, np.asarray(record["instance"], dtype=np.float64))
        elif args.problem == "cvrp":
            record = _cvrp(record, record["instance"])
        else:
            record = _pfsp(record, np.asarray(record["instance"], dtype=np.int64))
        normalized.append(
            {key: value for key, value in record.items() if not key.startswith("reference_")}
        )
    (directory / "test.json").write_text(
        json.dumps(normalized, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"problem": args.problem, "n": args.n, "count": len(normalized)}))


if __name__ == "__main__":
    main()
