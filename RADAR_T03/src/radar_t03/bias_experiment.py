"""T04 reduced-cost bias experiment on the official RADAR greedy search."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from rl4co.utils.ops import batchify, unbatchify

from .aggregate import gap_percent
from .bias import (
    attach_reduced_cost,
    decoder_logit_bias,
    reduced_cost_batch,
)
from .data import ProblemRuntime, load_runtime, problem_specs
from .runtime import seed_everything

BETAS = (0.0, 0.5, 1.0, 2.0, 4.0, 8.0)
VALIDATION_INSTANCES = 256
TEST_INSTANCES = 1024
BATCH_SIZE = 32


def _reward_shaped(
    runtime: ProblemRuntime,
    td_reset: Any,
    actions: torch.Tensor,
) -> torch.Tensor:
    td_expanded = batchify(td_reset, runtime.n_start)
    if runtime.env.normalize:
        reward, _ = runtime.env.get_reward(td_expanded, actions)
    else:
        reward = runtime.env.get_reward(td_expanded, actions)
    return unbatchify(reward, (runtime.n_augment, runtime.n_start))


@torch.inference_mode()
def biased_greedy_batch(
    runtime: ProblemRuntime,
    batch: Any,
    *,
    beta: float,
    reduced_cost: np.ndarray,
    reduced_scale: np.ndarray,
) -> dict[str, torch.Tensor]:
    """Run official multistart greedy on one batch with a decoder bias."""

    device = next(runtime.policy.parameters()).device
    batch = batch.to(device)
    with (
        torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"),
        decoder_logit_bias(runtime.policy.decoder, beta),
    ):
        td_aug = runtime.augmentation(batch.clone())
        td_reset = runtime.env.reset(td_aug)
        attach_reduced_cost(td_reset, reduced_cost, reduced_scale)
        out = runtime.policy(
            td_reset,
            runtime.env,
            return_actions=True,
            phase="val",
            calc_reward=False,
            num_starts=runtime.n_start,
            decode_type="multistart_greedy",
        )
        reward = _reward_shaped(runtime, td_reset, out["actions"])
        routes = unbatchify(
            out["actions"],
            (runtime.n_augment, runtime.n_start),
        )
        batch_size = int(batch.batch_size[0])
        flat_reward = reward.reshape(batch_size, -1)
        best_index = flat_reward.argmax(dim=-1)
        flat_routes = routes.reshape(batch_size, -1, routes.shape[-1])
        best_routes = torch.gather(
            flat_routes,
            1,
            best_index[:, None, None].expand(-1, 1, flat_routes.shape[-1]),
        ).squeeze(1)
        return {
            "costs": -flat_reward.max(dim=-1).values.float().cpu(),
            "routes": best_routes.long().cpu(),
        }


def _write_progress(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def _save_split(
    path: Path,
    *,
    costs: np.ndarray,
    routes: np.ndarray,
    instance_indices: np.ndarray,
    beta: float,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        costs=costs.astype(np.float32),
        routes=routes.astype(np.int32),
        instance_indices=instance_indices.astype(np.int32),
        beta=np.asarray(beta, dtype=np.float32),
    )


def _concatenate_routes(routes: list[np.ndarray]) -> np.ndarray:
    route_width = max(route.shape[1] for route in routes)
    padded_routes = []
    for route in routes:
        padded = np.full((route.shape[0], route_width), -1, dtype=np.int32)
        padded[:, : route.shape[1]] = route
        padded_routes.append(padded)
    return np.concatenate(padded_routes)


def _run_split(
    *,
    runtime: ProblemRuntime,
    beta: float,
    start_index: int,
    expected_instances: int,
) -> dict[str, np.ndarray]:
    seed_everything(0)
    costs: list[np.ndarray] = []
    routes: list[np.ndarray] = []
    instances: list[np.ndarray] = []
    negative_counts: list[np.ndarray] = []
    max_negatives: list[np.ndarray] = []
    stop_index = start_index + expected_instances
    for batch_index, batch in enumerate(runtime.loader):
        batch_start = batch_index * BATCH_SIZE
        batch_stop = batch_start + int(batch.batch_size[0])
        if batch_stop <= start_index or batch_start >= stop_index:
            continue
        local_start = max(start_index - batch_start, 0)
        local_stop = min(stop_index - batch_start, int(batch.batch_size[0]))

        full_batch = batch
        if local_start != 0 or local_stop != int(batch.batch_size[0]):
            batch = batch[local_start:local_stop]
        distance = batch["distance_matrix"].detach().cpu().numpy()
        reduced, batch_negative_counts, batch_max_negatives = reduced_cost_batch(distance)
        negative_counts.append(batch_negative_counts)
        max_negatives.append(batch_max_negatives)
        if np.any(batch_negative_counts):
            print(
                json.dumps(
                    {
                        "batch": batch_index,
                        "negative_reduced_costs_before_clip": batch_negative_counts.tolist(),
                        "max_negative": batch_max_negatives.tolist(),
                    }
                ),
                flush=True,
            )
        scales = distance.mean(axis=(1, 2)).astype(np.float32)
        result = biased_greedy_batch(
            runtime,
            batch,
            beta=beta,
            reduced_cost=reduced,
            reduced_scale=scales,
        )
        costs.append(result["costs"].numpy())
        routes.append(result["routes"].numpy())
        instances.append(np.arange(batch_start + local_start, batch_start + local_stop, dtype=np.int32))
        del full_batch, batch, distance, reduced
        torch.cuda.empty_cache()

    cost_array = np.concatenate(costs)
    route_array = _concatenate_routes(routes)
    instance_array = np.concatenate(instances)
    if len(cost_array) != expected_instances:
        raise ValueError(f"expected {expected_instances} instances, got {len(cost_array)}")
    return {
        "costs": cost_array,
        "routes": route_array,
        "instance_indices": instance_array,
        "negative_counts": np.concatenate(negative_counts),
        "max_negatives": np.concatenate(max_negatives),
    }


def _decision(baseline_gap: float, selected_gap: float) -> tuple[str, float]:
    if baseline_gap <= 0:
        return "unclear", 0.0
    reduction = 1.0 - selected_gap / baseline_gap
    if reduction >= 0.15:
        return "bias_helps", reduction
    if reduction < 0.05:
        return "bias_no", reduction
    return "unclear", reduction


def run_problem(
    *,
    problem: str,
    data_root: Path,
    run_dir: Path,
    device_index: int,
) -> dict[str, Any]:
    runtime = load_runtime(
        problem_specs(data_root)[problem],
        batch_size=BATCH_SIZE,
        device=torch.device(f"cuda:{device_index}"),
    )
    validation: dict[str, dict[str, Any]] = {}
    for beta in BETAS:
        result = _run_split(
            runtime=runtime,
            beta=beta,
            start_index=0,
            expected_instances=VALIDATION_INSTANCES,
        )
        path = run_dir / "raw" / problem / f"G_validation_beta_{beta:g}.npz"
        _save_split(
            path,
            costs=result["costs"],
            routes=result["routes"],
            instance_indices=result["instance_indices"],
            beta=beta,
        )
        validation[f"{beta:g}"] = {
            "mean_cost": float(result["costs"].mean()),
            "file": str(path.relative_to(run_dir)),
            "negative_reduced_cost_edges_before_clip": int(result["negative_counts"].sum()),
            "max_negative_before_clip": float(result["max_negatives"].max(initial=0.0)),
        }
        print(
            f"T04 {problem} validation beta={beta:g}: mean_cost={result['costs'].mean():.6f}",
            flush=True,
        )

    selected_beta = min(
        BETAS,
        key=lambda candidate: (validation[f"{candidate:g}"]["mean_cost"], candidate),
    )
    reference = problem_specs(data_root)[problem].reference_cost
    test_results: dict[str, Any] = {}
    for label, beta in (("beta_0", 0.0), ("selected", selected_beta)):
        result = _run_split(
            runtime=runtime,
            beta=beta,
            start_index=VALIDATION_INSTANCES,
            expected_instances=TEST_INSTANCES,
        )
        path = run_dir / "raw" / problem / f"G_test_{label}.npz"
        _save_split(
            path,
            costs=result["costs"],
            routes=result["routes"],
            instance_indices=result["instance_indices"],
            beta=beta,
        )
        gap = gap_percent(float(result["costs"].mean()), reference)
        test_results[label] = {
            "beta": beta,
            "mean_cost": float(result["costs"].mean()),
            "gap_percent": gap,
            "file": str(path.relative_to(run_dir)),
            "instance_indices": result["instance_indices"],
        }
        print(
            f"T04 {problem} test {label} beta={beta:g}: "
            f"mean_cost={result['costs'].mean():.6f} gap={gap:.4f}%",
            flush=True,
        )

    baseline_gap = test_results["beta_0"]["gap_percent"]
    selected_gap = test_results["selected"]["gap_percent"]
    decision, reduction = _decision(baseline_gap, selected_gap)
    summary = {
        "problem": problem,
        "validation": validation,
        "selected_beta": selected_beta,
        "test": {
            key: {k: v for k, v in value.items() if k != "instance_indices"}
            for key, value in test_results.items()
        },
        "relative_gap_reduction": reduction,
        "decision": decision,
        "criteria": {
            "bias_helps": "relative gap reduction >= 0.15",
            "bias_no": "relative gap reduction < 0.05",
            "unclear": "otherwise",
        },
    }
    return summary


def write_cost_csv(run_dir: Path, summaries: dict[str, dict[str, Any]]) -> None:
    rows = []
    for problem, summary in summaries.items():
        for label, metadata in summary["test"].items():
            path = run_dir / metadata["file"]
            with np.load(path) as payload:
                costs = payload["costs"]
                indices = payload["instance_indices"]
                routes = payload["routes"]
            for cost, index, route in zip(costs, indices, routes, strict=False):
                rows.append(
                    {
                        "problem": problem,
                        "subset": "test_last_1024",
                        "instance_index": int(index),
                        "variant": label,
                        "beta": metadata["beta"],
                        "cost": f"{float(cost):.6f}",
                        "route_source": "G_test_route",
                        "route_length": int(np.count_nonzero(route >= 0)),
                    }
                )
    output = run_dir / "per_instance_costs.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
