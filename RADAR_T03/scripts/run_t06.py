#!/usr/bin/env python3
"""T06 PyVRP local-search experiments."""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from rl4co.data.utils import load_npz_to_tensordict

from radar_t03.aggregate import checkpoint_rounds
from radar_t03.data import load_runtime, problem_specs
from radar_t03.runtime import seed_everything
from radar_t03.t05 import paired_bootstrap
from radar_t03.t06_ls import (
    RADARLocalSearch,
    action_to_solution,
    generate_g_routes,
    instance2data,
    pyvrp_cost,
    pyvrp_version,
    radar_action_cost,
    solution_to_action,
)
from radar_t03.t06_search import (
    ParallelLocalSearch,
    run_e1_to_ls_batch,
    run_els_batch,
    run_s_ls_batch,
    time_els_variant,
    time_t06_rounds,
)

PROBLEMS = ("atsp", "rcvrp", "rcvrptw")
SCREEN_INSTANCES = 256
G_BATCH_SIZE = 32

OOD_TASKS = (
    (
        "rcvrp_new_cities",
        "rcvrp",
        "test_data/rcvrp/rcvrp_n100_seed3333_out_of_distribution.npz",
        70.488,
    ),
    (
        "rcvrp_new_point_distribution",
        "rcvrp",
        "test_data/rcvrp/rcvrp_n100_seed3333_in_distribution_cluster.npz",
        22.553,
    ),
    (
        "atsp_new_cities",
        "atsp",
        "test_data/atsp/atsp_n100_seed3333_out_of_distribution.npz",
        38.903,
    ),
    (
        "rcvrptw_new_cities",
        "rcvrptw",
        "test_data/rcvrptw/rcvrptw_n100_seed3333_out_of_distribution.npz",
        118.513,
    ),
)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


REFERENCE_CONTEXTS: list[tuple[str, Any, Any]] = []


def _init_reference_worker(problem: str, tds: list[Any]) -> None:
    global REFERENCE_CONTEXTS
    REFERENCE_CONTEXTS = [(problem, td, instance2data(problem, td)) for td in tds]


def _solve_reference_worker(index: int) -> tuple[float, np.ndarray, float, bool]:
    from pyvrp import solve
    from pyvrp.stop import MaxRuntime

    problem, td, data = REFERENCE_CONTEXTS[index]
    started = time.perf_counter()
    result = solve(data, stop=MaxRuntime(20), seed=0)
    elapsed = time.perf_counter() - started
    action = solution_to_action(problem, result.best)
    cost = radar_action_cost(problem, td, action)
    return cost, action, elapsed, bool(result.best.is_feasible())


def _solve_reference_indexed(index: int) -> tuple[int, float, np.ndarray, float, bool]:
    cost, action, elapsed, feasible = _solve_reference_worker(index)
    return index, cost, action, elapsed, feasible


def cpu_model() -> str:
    try:
        output = subprocess.check_output(
            ["lscpu"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        for line in output.splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    return platform.processor() or "unknown"


def require_gpu1() -> None:
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in {"0", "1"}:
        raise RuntimeError("T06 GPU work requires CUDA_VISIBLE_DEVICES=0 or 1")


def load_td(problem: str, path: Path) -> Any:
    td = load_npz_to_tensordict(str(path))
    if problem == "rcvrp":
        td["demand"] = td["demand"] / td["capacity"].unsqueeze(-1)
        td["capacity"] = torch.ones_like(td["capacity"])
    return td


def _gap(cost: float, reference: float) -> float:
    return (cost / reference - 1.0) * 100.0


def _pad_routes(routes: list[np.ndarray]) -> np.ndarray:
    width = max(len(route) for route in routes)
    padded = np.full((len(routes), width), -1, dtype=np.int32)
    for index, route in enumerate(routes):
        padded[index, : len(route)] = route
    return padded


def local_search_group(
    *,
    problem: str,
    td: Any,
    routes: np.ndarray,
    costs: np.ndarray,
    output: Path,
    reference: float,
    seed: int,
) -> dict[str, Any]:
    improved_costs = []
    improved_routes = []
    seconds = []
    rejected = 0
    for index, (route, _) in enumerate(zip(routes, costs, strict=True)):
        local_search = RADARLocalSearch(problem, td[index], seed=seed + index)
        result = local_search.improve(route)
        improved_costs.append(result.radar_cost)
        improved_routes.append(result.action)
        seconds.append(result.seconds)
        rejected += int(not result.accepted)
    improved = np.asarray(improved_costs, dtype=np.float32)
    payload = {
        "instances": int(len(improved)),
        "original_mean_cost": float(np.mean(costs)),
        "improved_mean_cost": float(np.mean(improved)),
        "original_mean_gap_percent": _gap(float(np.mean(costs)), reference),
        "improved_mean_gap_percent": _gap(float(np.mean(improved)), reference),
        "mean_ls_seconds_single_thread": float(np.mean(seconds)),
        "rejected": rejected,
    }
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output / "routes.npz",
        original_costs=np.asarray(costs, dtype=np.float32),
        improved_costs=improved,
        original_routes=routes.astype(np.int32),
        improved_routes=_pad_routes(improved_routes),
        instance_indices=np.arange(len(improved), dtype=np.int32),
    )
    with (output / "costs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["instance_index", "original_cost", "improved_cost"],
        )
        writer.writeheader()
        for index, (original, new) in enumerate(zip(costs, improved, strict=True)):
            writer.writerow(
                {
                    "instance_index": index,
                    "original_cost": f"{float(original):.6f}",
                    "improved_cost": f"{float(new):.6f}",
                }
            )
    return payload


def run_cpu_ls(
    *,
    data_root: Path,
    run_dir: Path,
    t04_ood_root: Path,
    seed: int,
) -> dict[str, Any]:
    results: dict[str, Any] = {"seed": seed, "cpu": cpu_model(), "tasks": {}}
    for problem in PROBLEMS:
        with np.load(run_dir / "interface" / problem / "g_routes_256.npz") as payload:
            routes = payload["routes"]
            costs = payload["costs"]
        td = load_td(problem, problem_specs(data_root)[problem].data_path)
        task_name = f"{problem}_in_distribution"
        results["tasks"][task_name] = local_search_group(
            problem=problem,
            td=td,
            routes=routes[:SCREEN_INSTANCES],
            costs=costs[:SCREEN_INSTANCES],
            output=run_dir / "cpu_ls" / task_name / "G",
            reference=problem_specs(data_root)[problem].reference_cost,
            seed=seed,
        )
        _write_json(run_dir / "t06_cpu_ls.json", results)

    for label, problem, relative, reference in OOD_TASKS:
        td = load_td(problem, data_root / relative)
        for group in ("G", "E1"):
            routes = []
            costs = []
            for path in sorted((t04_ood_root / label / "raw" / group).glob("batch_*.npz")):
                with np.load(path) as payload:
                    routes.append(payload["routes"])
                    costs.append(payload["costs"])
            flattened_routes = [route for batch_routes in routes for route in batch_routes]
            results["tasks"][f"{label}_{group}"] = local_search_group(
                problem=problem,
                td=td,
                routes=_pad_routes(flattened_routes),
                costs=np.concatenate(costs),
                output=run_dir / "cpu_ls" / label / group,
                reference=reference,
                seed=seed,
            )
            _write_json(run_dir / "t06_cpu_ls.json", results)
    return results


def run_reference_solve(
    *,
    data_root: Path,
    run_dir: Path,
    workers: int,
    start: int = 0,
    count: int = SCREEN_INSTANCES,
    output_subdir: str = "references",
    problems: tuple[str, ...] = PROBLEMS,
) -> dict[str, Any]:
    import multiprocessing as mp

    payload: dict[str, Any] = {"workers": workers, "problems": {}}
    for problem in problems:
        td = load_td(problem, problem_specs(data_root)[problem].data_path)
        tds = [td[index].cpu() for index in range(start, start + count)]
        costs = np.empty(count, dtype=np.float32)
        times = np.empty(count, dtype=np.float32)
        feasible = np.zeros(count, dtype=bool)
        actions: list[np.ndarray | None] = [None] * count
        with mp.get_context("spawn").Pool(
            processes=workers,
            initializer=_init_reference_worker,
            initargs=(problem, tds),
        ) as pool:
            for completed, result in enumerate(
                pool.imap_unordered(_solve_reference_indexed, range(count)),
                start=1,
            ):
                index, cost, action, elapsed, is_feasible = result
                costs[index] = cost
                times[index] = elapsed
                feasible[index] = is_feasible
                actions[index] = action
                if completed % 16 == 0 or completed == count:
                    print(f"T06 reference {problem}: {completed}/{count}", flush=True)
        route_width = max(len(action) for action in actions if action is not None)
        routes = np.full((count, route_width), -1, dtype=np.int32)
        for index, action in enumerate(actions):
            if action is not None:
                routes[index, : len(action)] = action
        output = run_dir / output_subdir / problem
        output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output / "reference_solutions.npz",
            costs=costs,
            routes=routes,
            seconds=times,
            feasible=feasible,
            instance_indices=np.arange(start, start + count, dtype=np.int32),
        )
        payload["problems"][problem] = {
            "start": start,
            "instances": count,
            "mean_cost": float(costs.mean()),
            "mean_seconds": float(times.mean()),
            "max_seconds": float(times.max()),
            "feasible_instances": int(feasible.sum()),
        }
        summary_name = (
            "t06_references.json"
            if output_subdir == "references"
            else f"{output_subdir.replace('/', '_')}.json"
        )
        _write_json(run_dir / summary_name, payload)
    return payload


def run_smoke(
    *,
    data_root: Path,
    run_dir: Path,
    device_index: int,
    workers: int,
    seed: int,
    problems: tuple[str, ...],
) -> dict[str, Any]:
    require_gpu1()
    seed_everything(seed)
    results = {}
    device = torch.device(f"cuda:{device_index}")
    for problem in problems:
        runtime = load_runtime(
            problem_specs(data_root)[problem],
            batch_size=128,
            device=device,
        )
        batch = next(iter(runtime.loader))
        tds = [runtime.td[index].cpu() for index in range(int(batch.batch_size[0]))]
        ls = ParallelLocalSearch(problem=problem, tds=tds, workers=workers, seed=seed)
        try:
            seed_everything(seed)
            started = time.perf_counter()
            e1_result = run_e1_to_ls_batch(
                problem=problem,
                runtime=runtime,
                batch=batch,
                rounds=1,
                ls=ls,
            )
            e1_seconds = time.perf_counter() - started
            seed_everything(seed)
            started = time.perf_counter()
            s_result = run_s_ls_batch(
                problem=problem,
                runtime=runtime,
                batch=batch,
                rounds=2,
                ls=ls,
            )
            s_seconds = time.perf_counter() - started
            seed_everything(seed)
            started = time.perf_counter()
            els_result = run_els_batch(
                problem=problem,
                runtime=runtime,
                batch=batch,
                rounds=2,
                ls=ls,
            )
            els_seconds = time.perf_counter() - started
        finally:
            ls.close()
        results[problem] = {
            "e1_to_ls_seconds": e1_seconds,
            "s_ls_seconds": s_seconds,
            "e_ls_seconds": els_seconds,
            "e1_cost": float(e1_result["trajectory"][:, -1].mean()),
            "s_ls_cost": float(s_result["trajectory"][:, -1].mean()),
            "e_ls_cost": float(els_result["trajectory"][:, -1].mean()),
        }
        _write_json(run_dir / "t06_smoke.json", results)
        del runtime
        torch.cuda.empty_cache()
    return results


def _save_gpu_batch(
    path: Path,
    *,
    trajectory: np.ndarray,
    routes: np.ndarray,
    instance_indices: np.ndarray,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        trajectory=trajectory.astype(np.float32),
        costs=trajectory[:, -1].astype(np.float32),
        routes=_pad_routes([route for route in routes]).astype(np.int32),
        instance_indices=instance_indices.astype(np.int32),
    )


def run_full(
    *,
    data_root: Path,
    run_dir: Path,
    device_index: int,
    workers: int,
    seed: int,
) -> dict[str, Any]:
    require_gpu1()
    seed_everything(seed)
    device = torch.device(f"cuda:{device_index}")
    rounds_map = {"atsp": 98, "rcvrp": 554, "rcvrptw": 377}
    results: dict[str, Any] = {"seed": seed, "workers": workers, "problems": {}}
    timing_path = run_dir / "t06_timing.json"
    timing_all: dict[str, Any] = json.loads(timing_path.read_text()) if timing_path.exists() else {}
    for problem in ("rcvrp", "rcvrptw", "atsp"):
        runtime = load_runtime(
            problem_specs(data_root)[problem],
            batch_size=128,
            device=device,
        )
        task_root = run_dir / "gpu" / problem
        timing = timing_all.get(problem)
        groups = {"E1_LS": [], "S_LS": [], "E_LS": []}
        for batch_index, batch in enumerate(runtime.loader):
            if batch_index >= 2:
                break
            batch_start = batch_index * 128
            batch_tds = [
                runtime.td[index].cpu()
                for index in range(batch_start, batch_start + int(batch.batch_size[0]))
            ]
            ls = ParallelLocalSearch(
                problem=problem,
                tds=batch_tds,
                workers=workers,
                seed=seed + batch_start,
            )
            try:
                if timing is None:
                    seed_everything(seed)
                    timing = time_t06_rounds(
                        problem=problem,
                        runtime=runtime,
                        batch=batch,
                        ls=ls,
                        e1_rounds=rounds_map[problem],
                        repeats=20,
                    )
                    timing_all[problem] = timing
                    _write_json(run_dir / "t06_timing.json", timing_all)
                s_rounds = timing["s_ls_rounds"]
                els_rounds = timing["e_ls_rounds"]
                seed_everything(seed + batch_start)
                e1_result = run_e1_to_ls_batch(
                    problem=problem,
                    runtime=runtime,
                    batch=batch,
                    rounds=rounds_map[problem],
                    ls=ls,
                )
                seed_everything(seed + batch_start)
                s_result = run_s_ls_batch(
                    problem=problem,
                    runtime=runtime,
                    batch=batch,
                    rounds=s_rounds,
                    ls=ls,
                )
                seed_everything(seed + batch_start)
                els_result = run_els_batch(
                    problem=problem,
                    runtime=runtime,
                    batch=batch,
                    rounds=els_rounds,
                    ls=ls,
                )
            finally:
                ls.close()
            indices = np.arange(
                batch_start,
                batch_start + int(batch.batch_size[0]),
                dtype=np.int32,
            )
            for group, result in (
                ("E1_LS", e1_result),
                ("S_LS", s_result),
                ("E_LS", els_result),
            ):
                _save_gpu_batch(
                    task_root / group / f"batch_{batch_index:03d}.npz",
                    trajectory=result["trajectory"],
                    routes=result["routes"],
                    instance_indices=indices,
                )
                groups[group].append(result["trajectory"])
                torch.cuda.empty_cache()
            print(f"T06 {problem} batch {batch_index + 1}/2 complete", flush=True)

        reference = problem_specs(data_root)[problem].reference_cost
        problem_result: dict[str, Any] = {
            "reference_cost": reference,
            "timing": timing,
            "groups": {},
        }
        for group, arrays in groups.items():
            trajectory = np.concatenate(arrays, axis=0)
            group_result = {"rounds": int(trajectory.shape[1]), "checkpoints": {}}
            for fraction, round_count in checkpoint_rounds(trajectory.shape[1]).items():
                costs = trajectory[:, round_count - 1]
                group_result["checkpoints"][fraction] = {
                    "round": round_count,
                    "mean_cost": float(costs.mean()),
                    "gap_percent": _gap(float(costs.mean()), reference),
                }
            problem_result["groups"][group] = group_result
        e1_costs = np.concatenate(groups["E1_LS"], axis=0)[:, -1]
        els_costs = np.concatenate(groups["E_LS"], axis=0)[:, -1]
        s_costs = np.concatenate(groups["S_LS"], axis=0)[:, -1]
        problem_result["paired_final"] = {
            "E_LS_vs_E1_LS": paired_bootstrap(e1_costs, els_costs),
            "E_LS_vs_S_LS": paired_bootstrap(s_costs, els_costs),
        }
        results["problems"][problem] = problem_result
        _write_json(run_dir / "t06_gpu_results.json", results)
        del runtime
        torch.cuda.empty_cache()
    return results


def run_enhance(
    *,
    data_root: Path,
    run_dir: Path,
    device_index: int,
    workers: int,
    seed: int,
) -> dict[str, Any]:
    require_gpu1()
    device = torch.device(f"cuda:{device_index}")
    timing_base = json.loads((run_dir / "t06_timing.json").read_text())
    references = json.loads((run_dir / "t06_references.json").read_text())["problems"]
    variants = {
        "E_LS_lambda4": {"eas_lambda": 0.052, "k": 1, "teacher_from_ls": True},
        "E_LS_lambda16": {"eas_lambda": 0.208, "k": 1, "teacher_from_ls": True},
        "E_LS_k8": {"eas_lambda": None, "k": 8, "teacher_from_ls": True},
        "E_LS_nd": {"eas_lambda": None, "k": 1, "teacher_from_ls": False},
    }
    timing_out: dict[str, Any] = {}
    results: dict[str, Any] = {"workers": workers, "problems": {}}
    for problem in ("rcvrp", "rcvrptw"):
        runtime = load_runtime(
            problem_specs(data_root)[problem],
            batch_size=128,
            device=device,
        )
        batches = []
        for batch_index, batch in enumerate(runtime.loader):
            if batch_index >= 2:
                break
            batches.append((batch_index, batch))
        first_index, first_batch = batches[0]
        first_start = first_index * 128
        first_tds = [
            runtime.td[index].cpu()
            for index in range(first_start, first_start + int(first_batch.batch_size[0]))
        ]
        timing_ls = ParallelLocalSearch(
            problem=problem,
            tds=first_tds,
            workers=workers,
            seed=seed,
        )
        try:
            timing_out[problem] = {}
            for name, config in variants.items():
                seed_everything(seed)
                timing_out[problem][name] = time_els_variant(
                    problem=problem,
                    runtime=runtime,
                    batch=first_batch,
                    ls=timing_ls,
                    repeats=20,
                    **config,
                )
                _write_json(run_dir / "t06_supplement_timing.json", timing_out)
        finally:
            timing_ls.close()

        problem_results = {}
        reference = float(references[problem]["mean_cost"])
        base_rounds = int(timing_base[problem]["e_ls_rounds"])
        base_seconds = float(timing_base[problem]["e_ls_median_seconds"])
        for name, config in variants.items():
            measured = timing_out[problem][name]["median_seconds"]
            rounds = base_rounds
            if measured > 1.10 * base_seconds:
                rounds = max(1, int(base_rounds * base_seconds / measured))
            trajectories = []
            for batch_index, batch in batches:
                batch_start = batch_index * 128
                batch_tds = [
                    runtime.td[index].cpu()
                    for index in range(batch_start, batch_start + int(batch.batch_size[0]))
                ]
                ls = ParallelLocalSearch(
                    problem=problem,
                    tds=batch_tds,
                    workers=workers,
                    seed=seed + batch_start,
                )
                try:
                    seed_everything(seed + batch_start)
                    variant_result = run_els_batch(
                        problem=problem,
                        runtime=runtime,
                        batch=batch,
                        rounds=rounds,
                        ls=ls,
                        **config,
                    )
                finally:
                    ls.close()
                indices = np.arange(
                    batch_start,
                    batch_start + int(batch.batch_size[0]),
                    dtype=np.int32,
                )
                _save_gpu_batch(
                    run_dir / "supplement" / "gpu" / problem / name / f"batch_{batch_index:03d}.npz",
                    trajectory=variant_result["trajectory"],
                    routes=variant_result["routes"],
                    instance_indices=indices,
                )
                trajectories.append(variant_result["trajectory"])
                torch.cuda.empty_cache()
            trajectory = np.concatenate(trajectories)
            checkpoints = {}
            for fraction, round_count in checkpoint_rounds(rounds).items():
                mean_cost = float(trajectory[:, round_count - 1].mean())
                checkpoints[fraction] = {
                    "round": round_count,
                    "mean_cost": mean_cost,
                    "gap_percent": _gap(mean_cost, reference),
                }
            problem_results[name] = {
                "rounds": rounds,
                "timing_median_seconds": measured,
                "checkpoints": checkpoints,
            }
            results["problems"].setdefault(problem, {})[name] = problem_results[name]
            _write_json(run_dir / "t06_supplement_gpu.json", results)
        del runtime
        torch.cuda.empty_cache()
    return results


def run_interface(*, data_root: Path, run_dir: Path, device_index: int, seed: int) -> dict[str, Any]:
    require_gpu1()
    seed_everything(seed)
    device = torch.device(f"cuda:{device_index}")
    output = {}
    failures = []
    for problem in PROBLEMS:
        runtime = load_runtime(
            problem_specs(data_root)[problem],
            batch_size=G_BATCH_SIZE,
            device=device,
        )
        costs, routes = generate_g_routes(
            runtime=runtime,
            start=0,
            count=SCREEN_INSTANCES,
            batch_size=G_BATCH_SIZE,
        )
        raw_dir = run_dir / "interface" / problem
        raw_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            raw_dir / "g_routes_256.npz",
            costs=costs.astype(np.float32),
            routes=routes.astype(np.int32),
            instance_indices=np.arange(SCREEN_INSTANCES, dtype=np.int32),
        )

        max_roundtrip_error = 0.0
        max_pyvrp_error = 0.0
        infeasible = 0
        checked = 0
        for index, action in enumerate(routes):
            td = runtime.td[index]
            data = instance2data(problem, td)
            solution = action_to_solution(problem, data, action)
            restored = solution_to_action(problem, solution)
            original_cost = radar_action_cost(problem, td, action)
            restored_cost = radar_action_cost(problem, td, restored)
            roundtrip_error = abs(restored_cost - original_cost) / max(abs(original_cost), 1e-12)
            scale_error = abs(pyvrp_cost(solution) - original_cost) / max(abs(original_cost), 1e-12)
            max_roundtrip_error = max(max_roundtrip_error, roundtrip_error)
            max_pyvrp_error = max(max_pyvrp_error, scale_error)
            if solution.is_feasible():
                checked += 1
            else:
                infeasible += 1

        passed = (
            max_roundtrip_error < 1e-6
            and max_pyvrp_error < 1e-3
            and (problem != "rcvrptw" or infeasible == 0)
        )
        output[problem] = {
            "routes": SCREEN_INSTANCES,
            "max_roundtrip_relative_error": max_roundtrip_error,
            "max_pyvrp_relative_error": max_pyvrp_error,
            "feasible_routes": checked,
            "infeasible_routes": infeasible,
            "status": "pass" if passed else "fail",
        }
        if not passed:
            failures.append(problem)
        print(problem, json.dumps(output[problem], sort_keys=True), flush=True)
        del runtime
        torch.cuda.empty_cache()

    payload = {
        "status": "pass" if not failures else "fail",
        "failures": failures,
        "pyvrp_version": pyvrp_version(),
        "cpu": cpu_model(),
        "gpu": torch.cuda.get_device_name(0),
        "problems": output,
    }
    _write_json(run_dir / "t06_interface.json", payload)
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    interface = subparsers.add_parser("interface")
    interface.add_argument("--data-root", type=Path, required=True)
    interface.add_argument("--run-dir", type=Path, required=True)
    interface.add_argument("--device-index", type=int, default=0)
    interface.add_argument("--seed", type=int, default=0)
    cpu_ls = subparsers.add_parser("cpu-ls")
    cpu_ls.add_argument("--data-root", type=Path, required=True)
    cpu_ls.add_argument("--run-dir", type=Path, required=True)
    cpu_ls.add_argument("--t04-ood-root", type=Path, required=True)
    cpu_ls.add_argument("--seed", type=int, default=0)
    reference = subparsers.add_parser("reference-solve")
    reference.add_argument("--data-root", type=Path, required=True)
    reference.add_argument("--run-dir", type=Path, required=True)
    reference.add_argument("--workers", type=int, default=32)
    reference.add_argument("--start", type=int, default=0)
    reference.add_argument("--count", type=int, default=SCREEN_INSTANCES)
    reference.add_argument("--output-subdir", default="references")
    reference.add_argument("--problems", nargs="+", default=list(PROBLEMS))
    smoke = subparsers.add_parser("smoke")
    smoke.add_argument("--data-root", type=Path, required=True)
    smoke.add_argument("--run-dir", type=Path, required=True)
    smoke.add_argument("--device-index", type=int, default=0)
    smoke.add_argument("--workers", type=int, default=16)
    smoke.add_argument("--seed", type=int, default=0)
    smoke.add_argument("--problems", nargs="+", default=list(PROBLEMS))
    full = subparsers.add_parser("run-full")
    full.add_argument("--data-root", type=Path, required=True)
    full.add_argument("--run-dir", type=Path, required=True)
    full.add_argument("--device-index", type=int, default=0)
    full.add_argument("--workers", type=int, default=16)
    full.add_argument("--seed", type=int, default=0)
    enhance = subparsers.add_parser("enhance")
    enhance.add_argument("--data-root", type=Path, required=True)
    enhance.add_argument("--run-dir", type=Path, required=True)
    enhance.add_argument("--device-index", type=int, default=0)
    enhance.add_argument("--workers", type=int, default=16)
    enhance.add_argument("--seed", type=int, default=0)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "interface":
        payload = run_interface(
            data_root=args.data_root,
            run_dir=args.run_dir,
            device_index=args.device_index,
            seed=args.seed,
        )
    elif args.command == "cpu-ls":
        payload = run_cpu_ls(
            data_root=args.data_root,
            run_dir=args.run_dir,
            t04_ood_root=args.t04_ood_root,
            seed=args.seed,
        )
    elif args.command == "reference-solve":
        payload = run_reference_solve(
            data_root=args.data_root,
            run_dir=args.run_dir,
            workers=args.workers,
            start=args.start,
            count=args.count,
            output_subdir=args.output_subdir,
            problems=tuple(args.problems),
        )
    elif args.command == "smoke":
        payload = run_smoke(
            data_root=args.data_root,
            run_dir=args.run_dir,
            device_index=args.device_index,
            workers=args.workers,
            seed=args.seed,
            problems=tuple(args.problems),
        )
    elif args.command == "run-full":
        payload = run_full(
            data_root=args.data_root,
            run_dir=args.run_dir,
            device_index=args.device_index,
            workers=args.workers,
            seed=args.seed,
        )
    elif args.command == "enhance":
        payload = run_enhance(
            data_root=args.data_root,
            run_dir=args.run_dir,
            device_index=args.device_index,
            workers=args.workers,
            seed=args.seed,
        )
    else:
        raise ValueError(args.command)
    print(json.dumps(payload, indent=2, sort_keys=True))
    if args.command == "interface":
        return 0 if payload["status"] == "pass" else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
