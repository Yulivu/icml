#!/usr/bin/env python3

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from radar_t03.data import load_runtime, problem_specs
from radar_t03.t06_ls import action_to_solution, instance2data

root = Path("/data/yuli/projects/RADAR_T03/data")
run = Path("/data/yuli/projects/RADAR_T03/runs/t06_20261207")
runtime = load_runtime(
    problem_specs(root)["rcvrptw"],
    batch_size=32,
    device=torch.device("cpu"),
)
with np.load(run / "interface" / "rcvrptw" / "g_routes_256.npz") as payload:
    routes = payload["routes"]

for index, action in enumerate(routes):
    td = runtime.td[index]
    data = instance2data("rcvrptw", td)
    solution = action_to_solution("rcvrptw", data, action)
    if not solution.is_feasible():
        print(
            index,
            "complete",
            solution.is_complete(),
            "missing",
            solution.num_missing_clients(),
            "load",
            solution.excess_load(),
            "distance",
            solution.excess_distance(),
            "tw",
            solution.time_warp(),
            "routes",
            solution.num_routes(),
            "action",
            action.tolist(),
        )
