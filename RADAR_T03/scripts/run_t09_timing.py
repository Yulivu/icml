#!/usr/bin/env python3
"""Run the T09 ACVRP W/W+RO/W+SL timing comparison."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from radar_t03.data import load_runtime, problem_specs
from radar_t03.t06_search import ParallelLocalSearch, run_els_batch


PHASES = (
    "sampling",
    "ls",
    "ils",
    "state_construction",
    "follower_action",
    "loss_backward",
)


def write(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def summarize(rows: list[dict[str, float]]) -> dict[str, float]:
    result = {}
    for phase in PHASES:
        result[phase] = float(sum(row.get(phase, 0.0) for row in rows))
    result["total"] = float(sum(row.get("total", 0.0) for row in rows))
    return result


def run_group(
    *,
    name: str,
    mode: str | None,
    runtime: object,
    batch: object,
    workers: int,
    seed: int,
) -> dict[str, object]:
    tds = [runtime.td[index].cpu() for index in range(int(batch.batch_size[0]))]
    ls = ParallelLocalSearch(problem="rcvrp", tds=tds, workers=workers, seed=seed)
    started = time.perf_counter()
    try:
        result = run_els_batch(
            problem="rcvrp",
            runtime=runtime,
            batch=batch,
            rounds=3,
            ls=ls,
            k=8,
            ils_iterations=16,
            start=0,
            t09_mode=mode,
            t09_sample_count=64,
            imitation=True,
            collect_timing=True,
        )
    finally:
        ls.close()
    elapsed = time.perf_counter() - started
    rows = []
    for index, row in enumerate(result["timings"]):
        row = dict(row)
        row["total"] = float(sum(row.get(phase, 0.0) for phase in PHASES))
        row["round"] = index + 1
        rows.append(row)
    return {
        "group": name,
        "rounds": rows,
        "per_round_summary": summarize(rows),
        "wall_seconds": elapsed,
        "final_mean": float(np.asarray(result["trajectory"])[:, -1].mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261209)
    args = parser.parse_args()
    runtime = load_runtime(
        problem_specs(args.data_root)["rcvrp"],
        batch_size=8,
        device=torch.device("cuda:0"),
    )
    batch = next(iter(runtime.loader))
    output = {
        "instance_count": int(batch.batch_size[0]),
        "rounds": 3,
        "sample_count": 64,
        "k": 8,
        "ils_iterations": 16,
        "groups": {},
    }
    try:
        for name, mode in (("W+SL", "sl"), ("W+RO", "ro"), ("W", None)):
            output["groups"][name] = run_group(
                name=name,
                mode=mode,
                runtime=runtime,
                batch=batch,
                workers=args.workers,
                seed=args.seed + len(output["groups"]),
            )
            write(args.run_dir / "timing.json", output)
            print(json.dumps(output["groups"][name], indent=2, sort_keys=True), flush=True)
    finally:
        runtime.policy.cpu()
        torch.cuda.empty_cache()
    w_seconds = max(output["groups"]["W"]["per_round_summary"]["total"], 1e-12)
    ro_seconds = output["groups"]["W+RO"]["per_round_summary"]["total"]
    output["w_ro_over_w"] = ro_seconds / w_seconds
    output["ratio_setting"] = (
        "default"
        if output["w_ro_over_w"] <= 1.3
        else "16-solutions"
    )
    write(args.run_dir / "timing.json", output)
    print(json.dumps(output, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
