"""T04 out-of-distribution G and E1 evaluation."""

from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from rl4co.data.dataset import TensorDictDataset
from torch.utils.data import DataLoader

from .bias_experiment import biased_greedy_batch
from .data import ProblemRuntime, load_runtime, problem_specs
from .eas_bridge import EASDiverged, RadarEASRunner
from .runtime import seed_everything

OOD_TASKS = (
    (
        "rcvrp_new_cities",
        "rcvrp",
        "test_data/rcvrp/rcvrp_n100_seed3333_out_of_distribution.npz",
    ),
    (
        "rcvrp_new_point_distribution",
        "rcvrp",
        "test_data/rcvrp/rcvrp_n100_seed3333_in_distribution_cluster.npz",
    ),
    (
        "atsp_new_cities",
        "atsp",
        "test_data/atsp/atsp_n100_seed3333_out_of_distribution.npz",
    ),
    (
        "rcvrptw_new_cities",
        "rcvrptw",
        "test_data/rcvrptw/rcvrptw_n100_seed3333_out_of_distribution.npz",
    ),
)
E1_BATCH_SIZE = 128
G_BATCH_SIZE = 32


def make_loader(td: Any, batch_size: int) -> DataLoader:
    return DataLoader(
        TensorDictDataset(td.clone()),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=TensorDictDataset.collate_fn,
    )


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _save_g_batch(
    path: Path,
    *,
    result: dict[str, torch.Tensor],
    instance_indices: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        costs=result["costs"].numpy().astype(np.float32),
        routes=result["routes"].numpy().astype(np.int32),
        instance_indices=instance_indices.astype(np.int32),
    )


def _save_e1_batch(
    path: Path,
    *,
    result: dict[str, Any],
    instance_indices: np.ndarray,
) -> None:
    trajectory = torch.stack(result["trajectory"], dim=1).numpy().astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        trajectory=trajectory,
        costs=trajectory[:, -1],
        routes=result["routes"].numpy().astype(np.int32),
        instance_indices=instance_indices.astype(np.int32),
    )


def run_g(
    *,
    runtime: ProblemRuntime,
    task_root: Path,
) -> dict[str, Any]:
    seed_everything(0)
    loader = make_loader(runtime.td, G_BATCH_SIZE)
    output = task_root / "raw" / "G"
    instance_offset = 0
    means = []
    for batch_index, batch in enumerate(loader):
        path = output / f"batch_{batch_index:03d}.npz"
        if path.exists():
            with np.load(path) as payload:
                means.append(float(payload["costs"].mean()))
            instance_offset += int(batch.batch_size[0])
            continue
        distance = batch["distance_matrix"].detach().cpu().numpy()
        zeros = np.zeros_like(distance, dtype=np.float32)
        scales = distance.mean(axis=(1, 2)).astype(np.float32)
        result = biased_greedy_batch(
            runtime,
            batch,
            beta=0.0,
            reduced_cost=zeros,
            reduced_scale=scales,
        )
        indices = np.arange(
            instance_offset,
            instance_offset + int(batch.batch_size[0]),
            dtype=np.int32,
        )
        _save_g_batch(path, result=result, instance_indices=indices)
        means.append(float(result["costs"].mean()))
        instance_offset += int(batch.batch_size[0])
        print(
            f"OOD G batch {batch_index + 1} mean_cost={means[-1]:.6f}",
            flush=True,
        )
        torch.cuda.empty_cache()
    return {"batches": len(means), "mean_cost": float(np.mean(means))}


def run_e1(
    *,
    runtime: ProblemRuntime,
    task_root: Path,
    rounds: int,
) -> dict[str, Any]:
    seed_everything(0)
    loader = make_loader(runtime.td, E1_BATCH_SIZE)
    output = task_root / "raw" / "E1"
    instance_offset = 0
    means = []
    failures = []
    for batch_index, batch in enumerate(loader):
        path = output / f"batch_{batch_index:03d}.npz"
        if path.exists():
            with np.load(path) as payload:
                means.append(float(payload["costs"].mean()))
            instance_offset += int(batch.batch_size[0])
            continue
        indices = np.arange(
            instance_offset,
            instance_offset + int(batch.batch_size[0]),
            dtype=np.int32,
        )
        runner = RadarEASRunner(kind="E1", runtime=runtime, template_batch=batch)
        try:
            result = runner.run_batch_details(batch, rounds)
        except EASDiverged as exc:
            failures.append(
                {
                    "batch": batch_index,
                    "iteration": exc.iteration,
                    "rounds": rounds,
                    "kept_cost_mean": float(exc.kept[-1].mean()) if exc.kept else None,
                }
            )
            print(
                f"OOD E1 batch {batch_index + 1} diverged at {exc.iteration}/{rounds}",
                flush=True,
            )
            break
        _save_e1_batch(path, result=result, instance_indices=indices)
        means.append(float(result["trajectory"][-1].mean()))
        instance_offset += int(batch.batch_size[0])
        print(
            f"OOD E1 batch {batch_index + 1}/{len(loader)} mean_cost={means[-1]:.6f}",
            flush=True,
        )
        torch.cuda.empty_cache()
    return {
        "batches": len(means),
        "mean_cost": float(np.mean(means)) if means else None,
        "rounds": rounds,
        "failures": failures,
    }


def _write_group_csv(task_root: Path, group: str) -> Path:
    output = task_root / f"{group}_per_instance_costs.csv"
    rows = []
    for path in sorted((task_root / "raw" / group).glob("batch_*.npz")):
        with np.load(path) as payload:
            costs = payload["costs"]
            indices = payload["instance_indices"]
            routes = payload["routes"]
        for cost, index, route in zip(costs, indices, routes, strict=False):
            rows.append(
                {
                    "group": group,
                    "instance_index": int(index),
                    "cost": f"{float(cost):.6f}",
                    "route_length_saved": int(route.shape[0]),
                }
            )
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return output


def run_ood_task(
    *,
    label: str,
    problem: str,
    data_path: Path,
    data_root: Path,
    run_dir: Path,
    device_index: int,
    rounds: int,
) -> dict[str, Any]:
    task_root = run_dir / label
    spec = replace(problem_specs(data_root)[problem], data_path=data_path)
    runtime = load_runtime(
        spec,
        batch_size=E1_BATCH_SIZE,
        device=torch.device(f"cuda:{device_index}"),
    )
    g_summary = run_g(runtime=runtime, task_root=task_root)
    g_csv = _write_group_csv(task_root, "G")
    e1_summary = run_e1(runtime=runtime, task_root=task_root, rounds=rounds)
    e1_csv = _write_group_csv(task_root, "E1") if e1_summary["batches"] else None
    summary = {
        "label": label,
        "problem": problem,
        "data_file": str(data_path),
        "G": g_summary,
        "E1": e1_summary,
        "E1_minus_G_percent": (
            (e1_summary["mean_cost"] / g_summary["mean_cost"] - 1.0) * 100.0
            if e1_summary["mean_cost"] is not None
            else None
        ),
        "files": {
            "G_csv": str(g_csv.relative_to(run_dir)),
            "E1_csv": str(e1_csv.relative_to(run_dir)) if e1_csv else None,
        },
    }
    _write_json(task_root / "summary.json", summary)
    return summary
