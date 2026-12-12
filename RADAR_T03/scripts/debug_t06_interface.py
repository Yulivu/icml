#!/usr/bin/env python3

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from radar_t03.data import load_runtime, problem_specs
from radar_t03.t06_ls import (
    action_to_solution,
    generate_g_routes,
    instance2data,
    pyvrp_cost,
    radar_action_cost,
    solution_to_action,
)

root = Path("/data/yuli/projects/RADAR_T03/data")
for problem in ("rcvrp", "rcvrptw"):
    runtime = load_runtime(
        problem_specs(root)[problem],
        batch_size=1,
        device=torch.device("cuda"),
    )
    costs, routes = generate_g_routes(runtime=runtime, start=0, count=1, batch_size=1)
    action = routes[0]
    action = action[action >= 0]
    print("PROBLEM", problem, "cost", costs)
    print("action", action[:40], "length", len(action), "zeros", np.flatnonzero(action == 0)[:10])
    positive, counts = np.unique(action[action > 0], return_counts=True)
    missing = sorted(set(range(1, int(action.max()) + 1)) - set(positive.tolist()))
    duplicates = positive[counts > 1].tolist()
    print("missing", missing, "duplicates", duplicates)
    td = runtime.td[0]
    data = instance2data(problem, td)
    solution = action_to_solution(problem, data, action)
    print("routes", [route.visits() for route in solution.routes()])
    print(
        "feasible",
        solution.is_feasible(),
        "complete",
        solution.is_complete(),
        "missing",
        solution.num_missing_clients(),
        "excess_load",
        solution.excess_load(),
        "excess_distance",
        solution.excess_distance(),
        "time_warp",
        solution.time_warp(),
    )
    restored = solution_to_action(problem, solution)
    print("restored", restored[:40], "length", len(restored))
    print(
        "costs",
        radar_action_cost(problem, td, action),
        radar_action_cost(problem, td, restored),
        pyvrp_cost(solution),
    )
    print(
        "capacity",
        data.vehicle_types()[0].capacity,
        "clients",
        data.num_clients,
        "depots",
        data.num_depots,
        "delivery_sum",
        sum(client.delivery for client in data.clients()),
    )
