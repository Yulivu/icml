#!/usr/bin/env python3

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from radar_t03.data import load_runtime, problem_specs
from radar_t03.t06_search import ParallelLocalSearch, _els_step
from radar_t03.eas_bridge import RadarEASRunner
from radar_t03.t06_ls import radar_action_feasible

def main() -> None:
    root = Path("/data/yuli/projects/RADAR_T03/data")
    runtime = load_runtime(
        problem_specs(root)["rcvrp"],
        batch_size=128,
        device=torch.device("cuda"),
    )
    batch = next(iter(runtime.loader))
    tds = [runtime.td[index].cpu() for index in range(int(batch.batch_size[0]))]
    ls = ParallelLocalSearch(problem="rcvrp", tds=tds, workers=4, seed=0)
    runner = RadarEASRunner(kind="E1", runtime=runtime, template_batch=batch)
    state = runner.prepare_batch(batch)["state"]
    state["best_costs"] = np.full(int(batch.batch_size[0]), np.inf, dtype=np.float32)
    try:
        for _ in range(2):
            costs = _els_step(runner=runner, state=state, problem="rcvrp", tds=tds, ls=ls)
        action = state["best_solutions"][0].cpu().numpy()
        print("cost", costs[0])
        print("action", action.tolist())
        print("positive", action[action > 0].tolist())
        print("zeros", np.flatnonzero(action == 0).tolist())
        print("radar_feasible", radar_action_feasible("rcvrp", tds[0], action))
        demand = tds[0]["demand"].detach().cpu().numpy()
        routes = [
            segment[segment > 0]
            for segment in np.split(action, np.flatnonzero(action == 0))
            if (segment > 0).any()
        ]
        print("route_demands", [float(demand[route - 1].sum()) for route in routes])
    finally:
        ls.close()


if __name__ == "__main__":
    main()
