#!/usr/bin/env python3

from pathlib import Path

import torch

from radar_t03.data import load_runtime, problem_specs
from radar_t03.eas_bridge import RadarEASRunner

runtime = load_runtime(
    problem_specs(Path("/data/yuli/projects/RADAR_T03/data"))["rcvrp"],
    batch_size=128,
    device=torch.device("cuda"),
)
batch = next(iter(runtime.loader))
runner = RadarEASRunner(kind="E1", runtime=runtime, template_batch=batch)
result = runner.run_batch_details(batch, rounds=2)
print([float(item.mean()) for item in result["trajectory"]])
