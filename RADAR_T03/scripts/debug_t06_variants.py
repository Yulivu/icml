#!/usr/bin/env python3

from __future__ import annotations

from pathlib import Path

import torch

from radar_t03.data import load_runtime, problem_specs
from radar_t03.runtime import seed_everything
from radar_t03.t06_search import ParallelLocalSearch, run_els_batch


def main() -> None:
    root = Path("/data/yuli/projects/RADAR_T03/data")
    runtime = load_runtime(
        problem_specs(root)["rcvrp"],
        batch_size=128,
        device=torch.device("cuda"),
    )
    batch = next(iter(runtime.loader))
    tds = [runtime.td[index].cpu() for index in range(int(batch.batch_size[0]))]
    variants = {
        "lambda4": {"eas_lambda": 0.052},
        "lambda16": {"eas_lambda": 0.208},
        "k8": {"k": 8},
        "nd": {"teacher_from_ls": False},
    }
    for name, config in variants.items():
        ls = ParallelLocalSearch(problem="rcvrp", tds=tds, workers=8, seed=0)
        try:
            seed_everything(0)
            result = run_els_batch(
                problem="rcvrp",
                runtime=runtime,
                batch=batch,
                rounds=1,
                ls=ls,
                **config,
            )
            print(name, float(result["trajectory"][:, -1].mean()), flush=True)
        finally:
            ls.close()


if __name__ == "__main__":
    main()
